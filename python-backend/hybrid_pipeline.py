"""Experimental hybrid assessment pipeline (P1.0).

Modes:
* ``cv_only`` — local CV pipeline (P0.6) + strategy G fusion without LLM.
* ``hybrid``  — independent Vision LLM mode B + local CV + strategy G fusion.
  External AI is called only when BOTH the external-AI feature flag is on AND
  the caller passed explicit consent; otherwise the LLM source is reported as
  unavailable and the result is partial (never fabricated, never paid fallback).
* ``demo``    — offline demo: cached evidence matched strictly by image SHA256
  and re-fused locally; explicitly marked as demo, never presented as fresh AI.

Orchestration is a LangGraph state graph (see ``workflow.get_hybrid_graph``):
image validation already happened before this layer (``photo.inspect_photo``),
then quality gate → (CV analysis ∥ independent LLM analysis) → strategy G
evidence fusion → uncertainty/flag handling → result contract validation.

The pipeline never calculates repair cost and never trains on user input.
"""

from __future__ import annotations

import copy
import hashlib
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypedDict

from pydantic import ValidationError

from cv_pipeline import FullCvPipelineDetector
from demo_index import DEMO_SOURCE, find_demo_evidence
from gemini_first_fusion import (
    BUCKET_ADDITIONAL,
    BUCKET_CONFLICTS,
    BUCKET_PRIMARY,
    BUCKET_REJECTED,
    ENGINE_VERSION_G,
    claim_to_damage_contract,
    fuse_evidence_gemini_first,
)
from hybrid_config import (
    MODE_CV_ONLY,
    MODE_DEMO,
    MODE_HYBRID,
    PIPELINE_VERSION,
    external_ai_enabled,
    llm_model_id,
    llm_provider_name,
    llm_timeout_s,
)
from hybrid_contract import PhotoResult
from pricing_prep import build_pricing_prep
from schemas import PhotoInfo
from vision_llm_providers import (
    ImagePreparationError,
    PaidModelNotAllowedError,
    ProviderConfigurationError,
    create_provider,
    prepare_image,
)
from vision_llm_schemas import VisionAnalysis
from vision_prompts import build_analysis_prompt

CV_PIPELINE_VERSION = "0.6.0"
LLM_MODE = "B"

_SAFE_WORD = re.compile(r"[^a-z0-9_]+")


# ---------------------------------------------------------------------------
# Helpers / data classes
# ---------------------------------------------------------------------------

def _safe_code(text: Any, fallback: str = "unknown") -> str:
    cleaned = _SAFE_WORD.sub("_", str(text or "").lower()).strip("_")
    return cleaned[:80] or fallback


def _sanitize_warning(warning: Any) -> str:
    head = str(warning or "").split(":", 1)[0]
    return _safe_code(head, "cv_warning")


def _sanitize_error_codes(codes: list[str]) -> list[str]:
    return list(dict.fromkeys(c for c in (_safe_code(x, "") for x in codes) if c))


def quality_gate(photo: PhotoInfo) -> tuple[bool, list[str]]:
    """Same preliminary resolution gate as the legacy LangGraph workflow."""
    ok = min(photo.width, photo.height) >= 480 and max(photo.width, photo.height) >= 640
    return ok, ([] if ok else ["resolution_too_low"])


@dataclass
class CvRunResult:
    row: dict[str, Any]
    available: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass
class LlmRunResult:
    available: bool
    analysis: dict[str, Any] | None = None
    error: str | None = None
    provider: str | None = None
    model_id: str | None = None
    returned_model: str | None = None
    latency_ms: float = 0.0


class HybridPhotoState(TypedDict, total=False):
    # inputs
    photo_id: str
    photo: PhotoInfo
    image_bytes: bytes
    mode: str
    consent_external_ai: bool
    allow_external_ai: bool | None
    cv_runner: Callable[[str, bytes, PhotoInfo], CvRunResult] | None
    llm_runner: Callable[[bytes], LlmRunResult] | None
    demo_lookup: Callable[[bytes], dict[str, Any] | None] | None
    started_at: float
    # node outputs
    quality_ok: bool
    quality_warnings: list[str]
    quality: dict[str, Any]
    demo_evidence: dict[str, Any] | None
    demo_matched: bool
    cv_result: CvRunResult
    llm_result: LlmRunResult
    fusion: dict[str, Any]
    result: dict[str, Any]
    availability: dict[str, Any]


# ---------------------------------------------------------------------------
# CV runner (singleton detector: models are not reloaded per request)
# ---------------------------------------------------------------------------

_CV_LOCK = threading.Lock()
_CV_DETECTOR: FullCvPipelineDetector | None = None
_CV_INFER_LOCK = threading.Lock()


def get_cv_detector() -> FullCvPipelineDetector:
    global _CV_DETECTOR
    if _CV_DETECTOR is None:
        with _CV_LOCK:
            if _CV_DETECTOR is None:
                _CV_DETECTOR = FullCvPipelineDetector()
    return _CV_DETECTOR


def reset_cv_detector_for_tests() -> None:
    global _CV_DETECTOR
    with _CV_LOCK:
        _CV_DETECTOR = None


def _empty_cv_row(photo_id: str, photo: PhotoInfo) -> dict[str, Any]:
    return {
        "image_id": photo_id,
        "image_size": [photo.width, photo.height],
        "mapping": None,
        "parts": None,
        "parts_car_only": None,
        "warnings": [],
    }


def default_cv_runner(photo_id: str, image_bytes: bytes, photo: PhotoInfo) -> CvRunResult:
    t0 = time.perf_counter()
    try:
        detector = get_cv_detector()
        # ONNX sessions are reused; one inference at a time keeps small VPS/PC
        # memory predictable (app-level concurrency cap still applies).
        with _CV_INFER_LOCK:
            analysis = detector.analyze(image_bytes, photo)
    except Exception:
        return CvRunResult(
            row=_empty_cv_row(photo_id, photo),
            available=False,
            errors=["cv_pipeline_error"],
            warnings=[],
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    warnings = list(analysis.warnings or [])
    fusion_ok = analysis.fusion_analysis is not None
    mapping = analysis.mapping_result.to_dict() if analysis.mapping_result is not None else None
    parts = (
        [p.to_dict() for p in analysis.parts_analysis.parts]
        if analysis.parts_analysis is not None
        else []
    )
    row = {
        "image_id": photo_id,
        "image_size": [photo.width, photo.height],
        "mapping": mapping,
        "parts": parts,
        "parts_car_only": [p for p in parts if p.get("is_car_part")],
        "warnings": [_sanitize_warning(w) for w in warnings],
    }
    errors: list[str] = []
    warnings_out = [_sanitize_warning(w) for w in warnings]
    if not fusion_ok:
        reason = str(analysis.fusion_error or "")
        errors.append(
            "cv_model_unavailable" if "model" in reason else "cv_fusion_unavailable"
        )
    elif mapping is None:
        errors.append("cv_mapping_unavailable")
    if analysis.parts_error:
        warnings_out.append("cv_parts_unavailable")
    available = fusion_ok and mapping is not None
    if not available:
        row["mapping"] = None
        row["parts"] = None
        row["parts_car_only"] = None
    return CvRunResult(
        row=row,
        available=available,
        errors=_sanitize_error_codes(errors),
        warnings=list(dict.fromkeys(warnings_out)),
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


# ---------------------------------------------------------------------------
# LLM runner (independent mode B; consent + flag checked by caller)
# ---------------------------------------------------------------------------

def map_llm_error_kind(kind: Any) -> str:
    k = str(kind or "").lower()
    if "timeout" in k or "deadline" in k:
        return "llm_timeout"
    if "rate" in k or "quota" in k or "429" in k:
        return "llm_quota_or_rate_limit"
    if "invalid_json" in k or "schema" in k or "json" in k:
        return "llm_invalid_response"
    if any(tok in k for tok in ("401", "403", "auth", "api_key")):
        return "llm_auth_or_quota_error"
    if any(tok in k for tok in ("network", "transport", "connection")):
        return "llm_unavailable"
    return "llm_request_failed"


def default_llm_runner(image_bytes: bytes) -> LlmRunResult:
    t0 = time.perf_counter()
    provider = llm_provider_name()
    model_id = llm_model_id()

    def elapsed() -> float:
        return round((time.perf_counter() - t0) * 1000.0, 2)

    try:
        client = create_provider(
            provider, model_id, timeout_s=llm_timeout_s(), max_retries=1
        )
        prepared = prepare_image(image_bytes)
        prompt = build_analysis_prompt("B")
        result = client.generate_structured(
            [prepared], prompt, VisionAnalysis, mode=LLM_MODE
        )
    except PaidModelNotAllowedError:
        return LlmRunResult(
            False, error="llm_paid_model_refused", provider=provider, model_id=model_id,
            latency_ms=elapsed(),
        )
    except ProviderConfigurationError as exc:
        msg = str(exc)
        if "missing_env_var" in msg:
            err = "llm_missing_api_key"
        elif "P07_" in msg or "api_key" in msg:
            err = "llm_invalid_api_key_config"
        else:
            err = "llm_provider_not_configured"
        return LlmRunResult(
            False, error=err, provider=provider, model_id=model_id, latency_ms=elapsed()
        )
    except ImagePreparationError:
        return LlmRunResult(
            False, error="llm_image_prepare_failed", provider=provider, model_id=model_id,
            latency_ms=elapsed(),
        )
    except Exception:
        return LlmRunResult(
            False, error="llm_unavailable", provider=provider, model_id=model_id,
            latency_ms=elapsed(),
        )

    if not result.ok or result.parsed is None:
        return LlmRunResult(
            False,
            error=map_llm_error_kind(result.error_kind),
            provider=result.provider or provider,
            model_id=result.model_id or model_id,
            latency_ms=round(result.latency_ms or elapsed(), 2),
        )
    parsed = result.parsed
    analysis = parsed.model_dump() if hasattr(parsed, "model_dump") else dict(parsed)
    returned = _safe_code(result.model_returned or "", "") or None
    return LlmRunResult(
        True,
        analysis=analysis,
        error=None,
        provider=result.provider or provider,
        model_id=result.model_id or model_id,
        returned_model=returned,
        latency_ms=round(result.latency_ms or elapsed(), 2),
    )


# ---------------------------------------------------------------------------
# Fusion G -> API contract mapping
# ---------------------------------------------------------------------------

def _contract_item(claim: dict[str, Any], *, demo: bool = False) -> dict[str, Any]:
    contract = claim_to_damage_contract(claim)
    reasons = list(claim.get("status_reasons") or [])
    if demo:
        reasons.append("offline_demo_cached_evidence")
    provenance = dict(claim.get("provenance") or {})
    if demo:
        provenance = {**provenance, "demo": True, "offline_cache": True}
    return {
        "damage_id": contract["damage_id"],
        "vehicle_part": contract["vehicle_part"],
        "part_raw": claim.get("part_raw"),
        "part_cv_supported": bool(claim.get("part_cv_supported")),
        "damage_type": contract["damage_type"],
        "side": contract["side"],
        "severity": contract["severity"],
        "severity_unknown": contract["severity_unknown"],
        "bbox_xyxy": contract["evidence"].get("bbox_xyxy"),
        "mask_present": bool(contract["evidence"].get("mask_present")),
        "confidence_status": contract["confidence_status"],
        "reason_codes": list(dict.fromkeys(reasons)),
        "provenance": provenance,
        "evidence": contract["evidence"],
        "needs_user_confirmation": contract["needs_user_confirmation"],
        "needs_additional_photos": contract["needs_additional_photos"],
        "repair_eligibility": contract["repair_eligibility"],
        "repair_cost": None,
        "is_calibrated_probability": False,
    }


def _photo_context_summary(photo_context: dict[str, Any] | None) -> dict[str, Any]:
    if not photo_context:
        return {}
    keys = (
        "image_quality",
        "photo_sufficient",
        "insufficiency_reasons",
        "additional_views_recommended",
        "recommended_views",
        "damage_present",
        "uncertainty_level",
        "uncertainty_reasons",
    )
    out: dict[str, Any] = {}
    for key in keys:
        value = photo_context.get(key)
        if isinstance(value, list):
            out[key] = [str(v)[:200] for v in value[:10]]
        elif value is not None:
            out[key] = value
    return out


def _buckets_from_fusion(
    fusion: dict[str, Any], *, demo: bool
) -> dict[str, list[dict[str, Any]]]:
    return {
        "primary_findings": [
            _contract_item(c, demo=demo) for c in fusion.get(BUCKET_PRIMARY) or []
        ],
        "additional_candidates": [
            _contract_item(c, demo=demo) for c in fusion.get(BUCKET_ADDITIONAL) or []
        ],
        "conflicts": [
            _contract_item(c, demo=demo) for c in fusion.get(BUCKET_CONFLICTS) or []
        ],
        "rejected_candidates": [
            _contract_item(c, demo=demo) for c in fusion.get(BUCKET_REJECTED) or []
        ],
    }


def _quality_payload(photo: PhotoInfo, ok: bool, warnings: list[str]) -> dict[str, Any]:
    return {
        "format": photo.format,
        "width": photo.width,
        "height": photo.height,
        "bytes": photo.bytes,
        "quality_gate_ok": ok,
        "warnings": warnings,
    }


def _finalize_contract_result(result: dict[str, Any], started_at: float) -> dict[str, Any]:
    """Validate a photo result against the versioned contract.

    A result that fails contract validation is never returned as success:
    it becomes an explicit ``failed`` photo result with no findings.
    """
    candidate = dict(result)
    candidate["processing_time_ms"] = round(
        (time.perf_counter() - started_at) * 1000.0, 2
    )
    try:
        return PhotoResult.model_validate(candidate).model_dump()
    except ValidationError:
        fallback = {
            "photo_id": str(candidate.get("photo_id") or "unknown")[:64],
            "processing_status": "failed",
            "photo_quality": candidate.get("photo_quality"),
            "primary_findings": [],
            "additional_candidates": [],
            "conflicts": [],
            "rejected_candidates": [],
            "needs_additional_photos": False,
            "needs_user_confirmation": False,
            "processing_errors": ["result_validation_failed"],
            "processing_time_ms": candidate["processing_time_ms"],
            "pipeline_version": PIPELINE_VERSION,
            "model_versions": {
                "pipeline_version": PIPELINE_VERSION,
                "fusion_engine": ENGINE_VERSION_G,
                "cv_pipeline": None,
                "llm_provider": None,
                "llm_model": None,
                "llm_mode": None,
            },
            "warnings": ["result_validation_failed"],
            "uncertainty": {},
        }
        return PhotoResult.model_validate(fallback).model_dump()


# ---------------------------------------------------------------------------
# LangGraph nodes
# ---------------------------------------------------------------------------

def hybrid_quality_gate_node(state: HybridPhotoState) -> dict[str, Any]:
    photo = state["photo"]
    ok, warnings = quality_gate(photo)
    return {
        "quality_ok": ok,
        "quality_warnings": warnings,
        "quality": _quality_payload(photo, ok, warnings),
    }


def hybrid_route_after_quality(
    state: HybridPhotoState,
) -> str | list[str]:
    # A constant type hint would hide the fan-out; annotate explicitly.
    if not state.get("quality_ok"):
        return "request_new_photo"  # type: ignore[return-value]
    mode = state.get("mode")
    if mode == MODE_DEMO:
        return "demo_evidence"  # type: ignore[return-value]
    if mode == MODE_CV_ONLY:
        return "cv_analysis"  # type: ignore[return-value]
    if mode == MODE_HYBRID:
        return ["cv_analysis", "llm_analysis"]  # type: ignore[return-value]
    raise ValueError(f"unsupported_hybrid_mode:{mode}")


def hybrid_request_new_photo_node(state: HybridPhotoState) -> dict[str, Any]:
    mode = state["mode"]
    quality = state.get("quality") or _quality_payload(state["photo"], False, ["resolution_too_low"])
    result = {
        "photo_id": state["photo_id"],
        "processing_status": "needs_new_photo",
        "photo_quality": quality,
        "primary_findings": [],
        "additional_candidates": [],
        "conflicts": [],
        "rejected_candidates": [],
        "needs_additional_photos": True,
        "needs_user_confirmation": False,
        "processing_errors": [],
        "processing_time_ms": 0.0,
        "pipeline_version": PIPELINE_VERSION,
        "model_versions": {
            "pipeline_version": PIPELINE_VERSION,
            "fusion_engine": None,
            "cv_pipeline": None,
            "llm_provider": None,
            "llm_model": None,
            "llm_mode": None,
        },
        "warnings": list(state.get("quality_warnings") or ["resolution_too_low"]),
        "uncertainty": {},
    }
    availability = {
        "cv_available": False,
        "llm_available": False,
        "cv_error": "not_run_quality_gate_rejected",
        "llm_error": "not_run_quality_gate_rejected",
        "demo_mode": mode == MODE_DEMO,
        "demo_source": None,
    }
    return {
        "result": _finalize_contract_result(result, state.get("started_at", time.perf_counter())),
        "availability": availability,
    }


def hybrid_demo_node(state: HybridPhotoState) -> dict[str, Any]:
    """Strict SHA256 cache lookup only. Never fabricates an analysis."""
    started_at = state.get("started_at", time.perf_counter())
    lookup = state.get("demo_lookup") or find_demo_evidence
    try:
        evidence = lookup(state["image_bytes"])
    except Exception:
        evidence = None
    if not evidence or not isinstance(evidence, dict):
        result = {
            "photo_id": state["photo_id"],
            "processing_status": "failed",
            "photo_quality": state.get("quality"),
            "primary_findings": [],
            "additional_candidates": [],
            "conflicts": [],
            "rejected_candidates": [],
            "needs_additional_photos": False,
            "needs_user_confirmation": False,
            "processing_errors": ["demo_no_cached_evidence_for_image_sha256"],
            "processing_time_ms": 0.0,
            "pipeline_version": PIPELINE_VERSION,
            "model_versions": {
                "pipeline_version": PIPELINE_VERSION,
                "fusion_engine": ENGINE_VERSION_G,
                "cv_pipeline": "p06_cached_cv_rows",
                "llm_provider": "offline_cache_demo",
                "llm_model": "p071_cached_gemini_mode_b",
                "llm_mode": LLM_MODE,
            },
            "warnings": ["demo_no_cached_evidence"],
            "uncertainty": {},
        }
        availability = {
            "cv_available": False,
            "llm_available": False,
            "cv_error": "demo_no_cached_evidence",
            "llm_error": "demo_no_cached_evidence",
            "demo_mode": True,
            "demo_source": None,
        }
        return {
            "demo_evidence": None,
            "demo_matched": False,
            "result": _finalize_contract_result(result, started_at),
            "availability": availability,
        }
    return {"demo_evidence": evidence, "demo_matched": True}


def hybrid_cv_node(state: HybridPhotoState) -> dict[str, Any]:
    photo_id = state["photo_id"]
    photo = state["photo"]
    image_bytes = state["image_bytes"]
    runner = state.get("cv_runner") or default_cv_runner
    try:
        res = runner(photo_id, image_bytes, photo)
        if not isinstance(res, CvRunResult):
            raise TypeError("invalid_cv_runner_result")
    except Exception:
        res = CvRunResult(
            row=_empty_cv_row(photo_id, photo),
            available=False,
            errors=["cv_pipeline_error"],
        )
    return {"cv_result": res}


def hybrid_llm_node(state: HybridPhotoState) -> dict[str, Any]:
    provider = llm_provider_name()
    model = llm_model_id()
    override = state.get("allow_external_ai")
    external_allowed = external_ai_enabled() if override is None else bool(override)
    if not external_allowed:
        res = LlmRunResult(
            False, error="external_ai_disabled", provider=provider, model_id=model
        )
    elif not state.get("consent_external_ai"):
        res = LlmRunResult(
            False, error="external_ai_consent_required", provider=provider, model_id=model
        )
    else:
        runner = state.get("llm_runner") or default_llm_runner
        try:
            res = runner(state["image_bytes"])
            if not isinstance(res, LlmRunResult):
                raise TypeError("invalid_llm_runner_result")
        except Exception:
            res = LlmRunResult(
                False, error="llm_unavailable", provider=provider, model_id=model
            )
    return {"llm_result": res}


def hybrid_fusion_node(state: HybridPhotoState) -> dict[str, Any]:
    if state.get("result") is not None:
        # demo miss already produced a terminal failed result
        return {}
    mode = state["mode"]
    if mode == MODE_DEMO:
        evidence = state.get("demo_evidence") or {}
        row = copy.deepcopy(evidence.get("cv_row") or {})
        row["image_id"] = state["photo_id"]
        analysis = copy.deepcopy(evidence.get("llm_analysis"))
        fusion = fuse_evidence_gemini_first(
            row,
            analysis,
            provider="offline_cache_demo",
            model_id="p071_cached_gemini_mode_b",
            mode=LLM_MODE,
        )
        return {"fusion": fusion, "demo_matched": True}

    photo_id = state["photo_id"]
    photo = state["photo"]
    cv = state.get("cv_result") or CvRunResult(
        row=_empty_cv_row(photo_id, photo),
        available=False,
        errors=["cv_unavailable"],
    )
    llm = state.get("llm_result") or LlmRunResult(
        False,
        error="cv_only_mode_no_llm_requested"
        if mode == MODE_CV_ONLY
        else "llm_unavailable",
    )
    llm_ok = bool(mode == MODE_HYBRID and llm.available and isinstance(llm.analysis, dict))
    fusion = fuse_evidence_gemini_first(
        cv.row,
        llm.analysis if llm_ok else None,
        provider=llm.provider if mode == MODE_HYBRID else None,
        model_id=(llm.returned_model or llm.model_id)
        if (mode == MODE_HYBRID and llm_ok)
        else None,
        mode=LLM_MODE,
    )
    return {"fusion": fusion, "demo_matched": False}


def hybrid_finalize_node(state: HybridPhotoState) -> dict[str, Any]:
    if state.get("result") is not None:
        return {
            "result": state["result"],
            "availability": state.get("availability") or {},
        }

    started_at = state.get("started_at", time.perf_counter())
    mode = state["mode"]
    photo_id = state["photo_id"]
    photo = state["photo"]
    quality = state.get("quality") or _quality_payload(photo, True, [])
    fusion = state.get("fusion") or {}
    demo = bool(mode == MODE_DEMO and state.get("demo_matched"))

    if mode == MODE_DEMO:
        cv_available = demo
        llm_available = demo
        cv_error = None if demo else "demo_no_cached_evidence"
        llm_error = None if demo else "demo_no_cached_evidence"
        cv_errors: list[str] = []
        cv_warnings: list[str] = []
        llm_provider = "offline_cache_demo"
        llm_model = "p071_cached_gemini_mode_b"
        llm_mode = LLM_MODE
        status = "demo" if demo else "failed"
        processing_errors: list[str] = [] if demo else ["demo_no_cached_evidence_for_image_sha256"]
        warnings = (
            ["offline_demo_cached_evidence_not_fresh_ai"] if demo else ["demo_no_cached_evidence"]
        )
    else:
        cv = state.get("cv_result") or CvRunResult(
            row=_empty_cv_row(photo_id, photo),
            available=False,
            errors=["cv_unavailable"],
        )
        llm = state.get("llm_result") or LlmRunResult(
            False,
            error="cv_only_mode_no_llm_requested"
            if mode == MODE_CV_ONLY
            else "llm_unavailable",
        )
        cv_available = bool(cv.available)
        llm_available = bool(
            mode == MODE_HYBRID and llm.available and isinstance(llm.analysis, dict)
        )
        cv_errors = _sanitize_error_codes(list(cv.errors))
        cv_warnings = list(dict.fromkeys(cv.warnings))
        processing_errors = list(cv_errors)
        if mode == MODE_HYBRID and not llm_available:
            processing_errors = _sanitize_error_codes(
                processing_errors + [llm.error or "llm_unavailable"]
            )
        warnings = list(cv_warnings)
        if mode == MODE_HYBRID and not llm_available:
            warnings.append("llm_source_unavailable")
        if mode == MODE_CV_ONLY:
            warnings.append("cv_only_mode")
        warnings = list(dict.fromkeys(warnings))
        cv_error = (
            None
            if cv_available
            else (cv_errors[0] if cv_errors else "cv_unavailable")
        )
        llm_error = (
            None
            if (llm_available or mode == MODE_CV_ONLY)
            else (llm.error or "llm_unavailable")
        )
        llm_provider = llm.provider if mode == MODE_HYBRID else None
        llm_model = (
            (llm.returned_model or llm.model_id)
            if (mode == MODE_HYBRID and llm_available)
            else None
        )
        llm_mode = LLM_MODE if llm_available else None
        if mode == MODE_CV_ONLY:
            status = "ok" if cv_available else "failed"
        elif cv_available and llm_available:
            status = "ok"
        elif cv_available or llm_available:
            status = "partial"
        else:
            status = "failed"

    buckets = _buckets_from_fusion(
        fusion if (mode != MODE_DEMO or demo) else {}, demo=demo
    )
    photo_context = _photo_context_summary(fusion.get("photo_context"))
    summary = fusion.get("summary") or {}
    needs_additional_photos = bool(summary.get("needs_additional_photos")) or any(
        item.get("needs_additional_photos")
        for bucket in buckets.values()
        for item in bucket
    )
    needs_confirmation = any(
        item.get("needs_user_confirmation")
        for bucket in buckets.values()
        for item in bucket
    )
    if status == "failed":
        needs_confirmation = False

    module_versions = {
        "pipeline_version": PIPELINE_VERSION,
        "fusion_engine": ENGINE_VERSION_G if (fusion or mode == MODE_DEMO) else None,
        "cv_pipeline": (
            "p06_cached_cv_rows"
            if mode == MODE_DEMO
            else (CV_PIPELINE_VERSION if cv_available else None)
        ),
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "llm_mode": llm_mode if (demo or llm_available) else None,
    }
    result = {
        "photo_id": photo_id,
        "processing_status": status,
        "photo_quality": quality,
        "primary_findings": buckets["primary_findings"],
        "additional_candidates": buckets["additional_candidates"],
        "conflicts": buckets["conflicts"],
        "rejected_candidates": buckets["rejected_candidates"],
        "needs_additional_photos": needs_additional_photos,
        "needs_user_confirmation": needs_confirmation,
        "processing_errors": processing_errors,
        "processing_time_ms": 0.0,
        "pipeline_version": PIPELINE_VERSION,
        "model_versions": module_versions,
        "warnings": warnings,
        "uncertainty": photo_context,
    }
    availability = {
        "cv_available": bool(cv_available),
        "llm_available": bool(llm_available),
        "cv_error": cv_error,
        "llm_error": llm_error,
        "demo_mode": mode == MODE_DEMO,
        "demo_source": DEMO_SOURCE if demo else None,
    }
    return {
        "result": _finalize_contract_result(result, started_at),
        "availability": availability,
    }


# ---------------------------------------------------------------------------
# Per-photo assessment entry point (invokes the LangGraph hybrid graph)
# ---------------------------------------------------------------------------

def assess_photo_hybrid(
    *,
    photo_id: str,
    image_bytes: bytes,
    photo: PhotoInfo,
    mode: str,
    consent_external_ai: bool = False,
    allow_external_ai: bool | None = None,
    cv_runner: Callable[[str, bytes, PhotoInfo], CvRunResult] | None = None,
    llm_runner: Callable[[bytes], LlmRunResult] | None = None,
    demo_lookup: Callable[[bytes], dict[str, Any] | None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Assess one photo. Returns ``(PhotoResult dict, source_availability dict)``."""
    if mode not in {MODE_CV_ONLY, MODE_HYBRID, MODE_DEMO}:
        raise ValueError(f"unsupported_hybrid_mode:{mode}")
    from workflow import get_hybrid_graph  # local import avoids module cycle

    initial: HybridPhotoState = {
        "photo_id": photo_id,
        "photo": photo,
        "image_bytes": image_bytes,
        "mode": mode,
        "consent_external_ai": bool(consent_external_ai),
        "allow_external_ai": allow_external_ai,
        "cv_runner": cv_runner,
        "llm_runner": llm_runner,
        "demo_lookup": demo_lookup,
        "started_at": time.perf_counter(),
    }
    final_state: dict[str, Any] = get_hybrid_graph().invoke(initial)
    return final_state["result"], final_state["availability"]


# ---------------------------------------------------------------------------
# Assessment-level (multi-photo) assembly
# ---------------------------------------------------------------------------

def _cross_photo_links(photos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Offer possible-duplicate links to the user. Never auto-merge or sum."""
    links: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for i in range(len(photos)):
        for j in range(i + 1, len(photos)):
            pa, pb = photos[i], photos[j]
            for ba in ("primary_findings", "additional_candidates", "conflicts"):
                for ca in pa.get(ba) or []:
                    part_a = ca.get("vehicle_part")
                    type_a = ca.get("damage_type")
                    if not part_a or part_a == "unknown" or not type_a or type_a == "unknown":
                        continue
                    for bb in ("primary_findings", "additional_candidates", "conflicts"):
                        for cb in pb.get(bb) or []:
                            if ca.get("vehicle_part") != cb.get("vehicle_part"):
                                continue
                            if ca.get("damage_type") != cb.get("damage_type"):
                                continue
                            key = (ca["damage_id"], cb["damage_id"])
                            if key in seen:
                                continue
                            seen.add(key)
                            basis = [
                                "same_vehicle_part",
                                "same_damage_type",
                                "different_photos_requires_user_decision",
                                "no_automatic_damage_merge_or_summing",
                            ]
                            if (
                                ca.get("side") == cb.get("side")
                                and ca.get("side") != "unspecified"
                            ):
                                basis.append("same_reported_side")
                            digest = hashlib.sha256(
                                f"{key[0]}|{key[1]}".encode()
                            ).hexdigest()[:12]
                            links.append(
                                {
                                    "link_id": f"lnk_{digest}",
                                    "photo_id_a": pa["photo_id"],
                                    "damage_id_a": ca["damage_id"],
                                    "photo_id_b": pb["photo_id"],
                                    "damage_id_b": cb["damage_id"],
                                    "relation": "possible_duplicate",
                                    "basis": basis,
                                    "needs_user_decision": True,
                                    "user_decision": None,
                                }
                            )
    return links


def _overall_status(photo_statuses: list[str]) -> str:
    statuses = set(photo_statuses)
    if not statuses:
        return "failed"
    if statuses == {"demo"}:
        return "demo"
    if statuses == {"ok"}:
        return "ok"
    if statuses == {"needs_new_photo"}:
        return "needs_new_photo"
    if statuses == {"failed"}:
        return "failed"
    return "partial"


def run_hybrid_assessment(
    photos: list[tuple[str, bytes, PhotoInfo]],
    *,
    assessment_id: str,
    mode: str,
    vehicle: dict[str, Any] | None = None,
    consent_external_ai: bool = False,
    allow_external_ai: bool | None = None,
    cv_runner: Callable[[str, bytes, PhotoInfo], CvRunResult] | None = None,
    llm_runner: Callable[[bytes], LlmRunResult] | None = None,
    demo_lookup: Callable[[bytes], dict[str, Any] | None] | None = None,
) -> dict[str, Any]:
    """Run the hybrid pipeline over one or more photos and build the contract dict."""
    t0 = time.perf_counter()
    photo_results: list[dict[str, Any]] = []
    availabilities: list[dict[str, Any]] = []

    for photo_id, image_bytes, photo in photos:
        result, availability = assess_photo_hybrid(
            photo_id=photo_id,
            image_bytes=image_bytes,
            photo=photo,
            mode=mode,
            consent_external_ai=consent_external_ai,
            allow_external_ai=allow_external_ai,
            cv_runner=cv_runner,
            llm_runner=llm_runner,
            demo_lookup=demo_lookup,
        )
        photo_results.append(result)
        availabilities.append(availability)

    demo_mode = mode == MODE_DEMO
    cv_available = any(a["cv_available"] for a in availabilities)
    llm_available = any(a["llm_available"] for a in availabilities)
    cv_error = next((a["cv_error"] for a in availabilities if a.get("cv_error")), None)
    llm_error = next((a["llm_error"] for a in availabilities if a.get("llm_error")), None)
    demo_source = None
    if demo_mode:
        demo_source = next(
            (a["demo_source"] for a in availabilities if a.get("demo_source")), None
        )

    processing_errors: list[str] = []
    for result in photo_results:
        for err in result.get("processing_errors") or []:
            if err not in processing_errors:
                processing_errors.append(err)

    links = _cross_photo_links(photo_results)
    needs_additional = any(p.get("needs_additional_photos") for p in photo_results)
    needs_confirmation = any(p.get("needs_user_confirmation") for p in photo_results) or any(
        link.get("needs_user_decision") for link in links
    )
    status = _overall_status([p["processing_status"] for p in photo_results])

    if demo_mode:
        model_versions = {
            "pipeline_version": PIPELINE_VERSION,
            "fusion_engine": ENGINE_VERSION_G,
            "cv_pipeline": "p06_cached_cv_rows" if cv_available else None,
            "llm_provider": "offline_cache_demo" if llm_available else None,
            "llm_model": "p071_cached_gemini_mode_b" if llm_available else None,
            "llm_mode": LLM_MODE if llm_available else None,
        }
    else:
        llm_provider = None
        llm_model = None
        llm_mode = None
        for result in photo_results:
            mv = result.get("model_versions") or {}
            if mv.get("llm_provider"):
                llm_provider = mv.get("llm_provider")
                llm_model = mv.get("llm_model")
                llm_mode = mv.get("llm_mode")
                break
        model_versions = {
            "pipeline_version": PIPELINE_VERSION,
            "fusion_engine": ENGINE_VERSION_G,
            "cv_pipeline": CV_PIPELINE_VERSION if cv_available else None,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_mode": llm_mode,
        }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload: dict[str, Any] = {
        "contract_version": PIPELINE_VERSION,
        "assessment_id": assessment_id,
        "vehicle_id": None,
        "vehicle": vehicle,
        "processing_status": status,
        "demo": demo_mode,
        "photos": photo_results,
        "cross_photo_links": links,
        "source_availability": {
            "cv_available": cv_available,
            "llm_available": llm_available,
            "cv_error": cv_error,
            "llm_error": llm_error,
            "demo_mode": demo_mode,
            "demo_source": demo_source,
        },
        "needs_additional_photos": needs_additional,
        "needs_user_confirmation": needs_confirmation,
        "processing_errors": processing_errors,
        "pipeline_version": PIPELINE_VERSION,
        "model_versions": model_versions,
        "processing_time_ms": elapsed_ms,
        "processing_time": round(elapsed_ms / 1000.0, 3),
        "repair_cost": None,
        "repair_cost_note": "repair_cost_not_computed_pricing_engine_pending",
    }
    payload["pricing_prep"] = build_pricing_prep(payload)
    return payload


__all__ = [
    "CV_PIPELINE_VERSION",
    "CvRunResult",
    "HybridPhotoState",
    "LlmRunResult",
    "assess_photo_hybrid",
    "default_cv_runner",
    "default_llm_runner",
    "get_cv_detector",
    "hybrid_cv_node",
    "hybrid_demo_node",
    "hybrid_finalize_node",
    "hybrid_fusion_node",
    "hybrid_llm_node",
    "hybrid_quality_gate_node",
    "hybrid_request_new_photo_node",
    "hybrid_route_after_quality",
    "map_llm_error_kind",
    "quality_gate",
    "reset_cv_detector_for_tests",
    "run_hybrid_assessment",
]
