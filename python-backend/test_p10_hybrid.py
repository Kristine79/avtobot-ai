"""P1.0 tests for the experimental hybrid backend integration.

All tests are offline: CV/LLM runners are injected or the demo cache is
patched with synthetic fixtures. No external AI request is ever made.
"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import threading
import time
import zlib
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as app_module
import demo_index
import hitl_store
import hybrid_config
import hybrid_pipeline
from app import _get_semaphore, app, reset_rate_limiter_for_tests
from hybrid_contract import CONTRACT_VERSION, HybridAssessmentResponse, PhotoResult
from hybrid_pipeline import (
    CvRunResult,
    LlmRunResult,
    assess_photo_hybrid,
    default_cv_runner,
    default_llm_runner,
    map_llm_error_kind,
    run_hybrid_assessment,
)
from photo import inspect_photo
from pricing_prep import build_pricing_prep

client = TestClient(app)

ENV_VARS = (
    "AVTOBOT_DETECTOR",
    "AVTOBOT_HYBRID_ENABLED",
    "AVTOBOT_ASSESSMENT_MODE",
    "AVTOBOT_HYBRID_MODES",
    "AVTOBOT_EXTERNAL_AI_ENABLED",
    "AVTOBOT_HYBRID_LLM_PROVIDER",
    "AVTOBOT_HYBRID_LLM_MODEL",
    "AVTOBOT_MAX_CONCURRENT",
    "AVTOBOT_LLM_TIMEOUT_S",
    "AVTOBOT_REQUEST_TIMEOUT_S",
    "AVTOBOT_MAX_PHOTOS",
    "AVTOBOT_RATE_LIMIT_PER_MINUTE",
    "AVTOBOT_HYBRID_API_KEY",
    "AVTOBOT_CORS_ORIGINS",
    "AVTOBOT_HITL_STORE_DIR",
    "P07_GEMINI_API_KEY",
    "P07_OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
)


@pytest.fixture(autouse=True)
def clean_hybrid_env(monkeypatch, tmp_path):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AVTOBOT_HITL_STORE_DIR", str(tmp_path / "hitl"))
    reset_rate_limiter_for_tests()
    yield
    reset_rate_limiter_for_tests()


def enable_hybrid(monkeypatch, **extra: str) -> None:
    monkeypatch.setenv("AVTOBOT_HYBRID_ENABLED", "1")
    for key, value in extra.items():
        monkeypatch.setenv(key, value)


# ---------------------------------------------------------------------------
# Image / fixture builders
# ---------------------------------------------------------------------------


def make_image(width=800, height=600, fmt="JPEG", color="white") -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format=fmt)
    return buf.getvalue()


VALID_IMG = make_image(800, 600, "JPEG", "white")
VALID_IMG2 = make_image(800, 600, "JPEG", "gray")
LOW_RES_IMG = make_image(320, 240)
VALID_PHOTO = inspect_photo(VALID_IMG)


def fake_png_with_dimensions(width: int, height: int) -> bytes:
    """Patch PNG IHDR dimensions while keeping a valid CRC (no big decode)."""
    base = bytearray(make_image(2, 2, "PNG"))
    base[16:20] = width.to_bytes(4, "big")
    base[20:24] = height.to_bytes(4, "big")
    crc = zlib.crc32(bytes(base[12:29])) & 0xFFFFFFFF
    base[29:33] = crc.to_bytes(4, "big")
    return bytes(base)


def cv_mapping(index, label, part, bbox):
    return {
        "damage_index": index,
        "damage_label": label,
        "damage_confidence": 0.8,
        "damage_bbox_xyxy": bbox,
        "status": "confirmed",
        "mapping_confidence": 0.7,
        "primary_part": {"part_label": part},
        "alternatives": [],
        "has_damage_mask": False,
        "reasons": [],
    }


def simple_row(photo_id="ph_test", damages=None, parts=None):
    if damages is None:
        damages = [("dent", "front_bumper", [10, 10, 100, 100])]
    mappings = [
        cv_mapping(i, label, part, bbox)
        for i, (label, part, bbox) in enumerate(damages)
    ]
    if parts is None:
        parts = [{"part_label": part} for _, part, _ in damages]
    return {
        "image_id": photo_id,
        "image_size": [800, 600],
        "mapping": {"mappings": mappings},
        "parts": parts,
        "parts_car_only": parts,
        "warnings": [],
    }


def llm_analysis(
    damages=None,
    *,
    damage_present="yes",
    photo_sufficient=True,
    location="center",
):
    if damages is None:
        damages = [("dent", "front bumper", "certain")]
    items = []
    if damage_present == "yes":
        for entry in damages:
            if len(entry) == 2:
                typ, part = entry
                certainty = "certain"
            else:
                typ, part, certainty = entry
            items.append(
                {
                    "damage_type": typ,
                    "part_name": part,
                    "approximate_location": location,
                    "visible_severity": "moderate",
                    "certainty": certainty,
                    "evidence": "visible damage",
                    "artifact_likelihood": "none",
                }
            )
    return {
        "schema_version": "vision_llm_schema.v1",
        "image_quality": "good" if photo_sufficient else "limited",
        "photo_sufficient": photo_sufficient,
        "insufficiency_reasons": [] if photo_sufficient else ["blur"],
        "additional_views_recommended": False,
        "recommended_views": [],
        "vehicle_view": "front",
        "visible_parts": [
            {"part_name": "front bumper", "visibility": "clear", "evidence": "visible"}
        ],
        "damage_present": damage_present,
        "damages": items,
        "artifacts": [],
        "uncertainty_level": "low" if photo_sufficient else "medium",
        "uncertainty_reasons": [] if photo_sufficient else ["blur"],
        "limitations": [],
        "notes": [],
    }


def multi_bucket_evidence() -> dict:
    """Fixture with matched, CV-only, LLM-only, conflict and duplicate claims."""
    row = {
        "image_id": "fixture_original",
        "image_size": [800, 600],
        "mapping": {
            "mappings": [
                cv_mapping(0, "dent", "front_bumper", [10, 10, 100, 100]),
                cv_mapping(1, "scratch", "back_door", [200, 200, 300, 300]),
                cv_mapping(2, "dent", "front_door", [300, 100, 400, 200]),
            ]
        },
        "parts": [
            {"part_label": "front_bumper"},
            {"part_label": "back_door"},
            {"part_label": "front_door"},
        ],
        "parts_car_only": [{"part_label": "front_bumper"}],
        "warnings": [],
    }
    llm = llm_analysis(
        damages=[
            ("dent", "front bumper", "certain"),
            ("scratch", "front door", "certain"),
            ("scratch", "hood", "certain"),
            ("dent", "front bumper", "certain"),
        ]
    )
    return {"cv_row": row, "llm_analysis": llm, "source": "fixture_demo_evidence"}


def fixture_lookup(_image_bytes: bytes) -> dict:
    return multi_bucket_evidence()


def fixture_run(photos, *, assessment_id, mode, vehicle=None, consent_external_ai=False, **kwargs):
    return run_hybrid_assessment(
        photos,
        assessment_id=assessment_id,
        mode="demo",
        vehicle=vehicle,
        demo_lookup=fixture_lookup,
    )


def make_api_payload(assessment_id="a" * 32) -> dict:
    return run_hybrid_assessment(
        [("ph_fixture_1", VALID_IMG, VALID_PHOTO)],
        assessment_id=assessment_id,
        mode="demo",
        demo_lookup=fixture_lookup,
    )


def cv_runner_ok(damages=None):
    def runner(photo_id, image_bytes, photo):
        return CvRunResult(row=simple_row(photo_id, damages=damages), available=True)

    return runner


def llm_runner_ok(damages=None, **kwargs):
    def runner(_image_bytes):
        return LlmRunResult(
            True,
            analysis=llm_analysis(damages=damages, **kwargs),
            provider="gemini",
            model_id="gemini-3.5-flash-lite",
            returned_model="gemini-3.5-flash-lite",
        )

    return runner


# ---------------------------------------------------------------------------
# Flags / status / legacy compatibility
# ---------------------------------------------------------------------------


def test_defaults_keep_hybrid_off_and_legacy_default():
    assert hybrid_config.hybrid_enabled() is False
    assert hybrid_config.assessment_mode() == "legacy"
    assert hybrid_config.external_ai_enabled() is False
    assert hybrid_config.max_concurrent_assessments() == 1
    assert hybrid_config.max_photos_per_assessment() == 10
    assert hybrid_config.llm_timeout_s() == 60.0
    assert hybrid_config.hybrid_api_key() is None
    assert hybrid_config.cors_origins() == []


def test_config_invalid_values_fall_back_safely(monkeypatch):
    monkeypatch.setenv("AVTOBOT_ASSESSMENT_MODE", "paid_magic")
    monkeypatch.setenv("AVTOBOT_HYBRID_LLM_PROVIDER", "openai")
    monkeypatch.setenv("AVTOBOT_MAX_CONCURRENT", "999")
    monkeypatch.setenv("AVTOBOT_CORS_ORIGINS", "*, http://localhost:5000/ ")
    assert hybrid_config.assessment_mode() == "legacy"
    assert hybrid_config.llm_provider_name() == "gemini"
    assert hybrid_config.max_concurrent_assessments() == 16
    assert hybrid_config.cors_origins() == ["http://localhost:5000"]


def test_status_endpoint_default_off_and_legacy_health_unchanged():
    status = client.get("/v3/status")
    assert status.status_code == 200
    body = status.json()
    assert body["enabled"] is False
    assert body["allowed_modes"] == []
    assert body["external_ai_enabled"] is False
    assert body["legacy_default_unchanged"] is True
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["engine"] == "langgraph"
    assert health.json()["detector"] == "not_configured"


def test_v3_endpoints_disabled_by_default():
    resp = client.post(
        "/v3/assessment",
        files=[("photos", ("car.jpg", VALID_IMG, "image/jpeg"))],
        data={"mode": "demo"},
    )
    assert resp.status_code == 503
    assert resp.json()["detail"] == "hybrid_experimental_disabled"
    assert client.get("/v3/assessment/" + "a" * 32).status_code == 503
    assert client.post("/v3/assessment/" + "a" * 32 + "/review", json={}).status_code == 503


def test_status_enabled_and_mode_subset(monkeypatch):
    enable_hybrid(monkeypatch, AVTOBOT_HYBRID_MODES="demo, cv_only")
    body = client.get("/v3/status").json()
    assert body["enabled"] is True
    assert body["allowed_modes"] == ["cv_only", "demo"]
    assert body["external_ai_enabled"] is False


def test_legacy_v2_endpoint_unchanged_when_hybrid_enabled(monkeypatch):
    enable_hybrid(monkeypatch)
    resp = client.post(
        "/v2/assessment/photo",
        files={"photo": ("photo.jpg", VALID_IMG, "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "detector_unavailable"
    assert body["repair_cost"] is None
    assert body["steps"] == ["quality_gate", "detector_not_configured"]


# ---------------------------------------------------------------------------
# Contract shape
# ---------------------------------------------------------------------------


def test_contract_top_level_and_damage_fields():
    payload = make_api_payload()
    validated = HybridAssessmentResponse.model_validate(payload)
    dumped = validated.model_dump()
    for key in (
        "assessment_id",
        "vehicle_id",
        "processing_status",
        "photos",
        "source_availability",
        "needs_additional_photos",
        "needs_user_confirmation",
        "processing_errors",
        "pipeline_version",
        "model_versions",
        "processing_time",
        "repair_cost",
        "pricing_prep",
    ):
        assert key in dumped
    assert dumped["contract_version"] == CONTRACT_VERSION
    assert dumped["pipeline_version"] == "p10.hybrid.v1"
    assert dumped["repair_cost"] is None
    photo = dumped["photos"][0]
    for key in (
        "photo_id",
        "processing_status",
        "photo_quality",
        "primary_findings",
        "additional_candidates",
        "conflicts",
        "rejected_candidates",
        "needs_additional_photos",
        "needs_user_confirmation",
        "processing_errors",
        "processing_time_ms",
        "pipeline_version",
        "model_versions",
    ):
        assert key in photo
    all_items = [
        item
        for bucket in (
            "primary_findings",
            "additional_candidates",
            "conflicts",
            "rejected_candidates",
        )
        for item in photo[bucket]
    ]
    assert len(all_items) >= 4
    for item in all_items:
        for key in (
            "damage_id",
            "vehicle_part",
            "damage_type",
            "side",
            "severity",
            "severity_unknown",
            "bbox_xyxy",
            "mask_present",
            "provenance",
            "confidence_status",
            "reason_codes",
            "repair_eligibility",
            "repair_cost",
            "evidence",
        ):
            assert key in item
        assert item["repair_cost"] is None
        assert item["is_calibrated_probability"] is False
        assert "bbox_xyxy" in item["evidence"]
    serialized = json.dumps(dumped, ensure_ascii=False)
    assert "C:\\\\" not in serialized
    assert "/tmp/" not in serialized
    assert "P07_" not in serialized


def test_cv_bbox_only_from_cv_and_llm_only_has_no_coords():
    row = simple_row("ph_x", damages=[("dent", "front_bumper", [10, 20, 110, 120])])
    res = run_hybrid_assessment(
        [("ph_x", VALID_IMG, VALID_PHOTO)],
        assessment_id="1" * 32,
        mode="hybrid",
        consent_external_ai=True,
        allow_external_ai=True,
        cv_runner=lambda pid, b, p: CvRunResult(row=row, available=True),
        llm_runner=llm_runner_ok(
            damages=[("dent", "front bumper", "certain"), ("scratch", "hood", "certain")]
        ),
    )
    photo = res["photos"][0]
    matched = next(c for c in photo["primary_findings"] if c["vehicle_part"] == "front_bumper")
    llm_only = next(c for c in photo["primary_findings"] if c["vehicle_part"] == "hood")
    assert matched["bbox_xyxy"] == [10, 20, 110, 120]
    assert matched["confidence_status"] == "confirmed"
    assert matched["provenance"]["cv_sources"] and matched["provenance"]["llm_sources"]
    assert llm_only["bbox_xyxy"] is None
    assert llm_only["confidence_status"] == "uncertain"
    assert "llm_only_not_auto_confirmed" in llm_only["reason_codes"]
    assert llm_only["needs_user_confirmation"] is True
    assert llm_only["evidence"]["cv_evidence_count"] == 0
    assert llm_only["provenance"]["cv_sources"] == []
    assert llm_only["provenance"]["llm_sources"]
    HybridAssessmentResponse.model_validate(res)


# ---------------------------------------------------------------------------
# Offline demo mode
# ---------------------------------------------------------------------------


def test_demo_index_requires_exact_sha256_and_ignores_annotations(monkeypatch, tmp_path):
    monkeypatch.setattr(demo_index, "ROOT", tmp_path)
    monkeypatch.setattr(demo_index, "CV_ROWS_PATH", tmp_path / "cv_rows.json")
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setattr(demo_index, "LLM_CACHE_DIR", cache_dir)

    images = tmp_path / "images"
    images.mkdir()
    img_bytes = VALID_IMG
    (images / "img1.jpg").write_bytes(img_bytes)
    (cv := tmp_path / "cv_rows.json").write_text(
        json.dumps(
            {
                "results": [
                    {
                        "image_id": "img1",
                        "image_path": "images/img1.jpg",
                        "mapping": {"mappings": []},
                    },
                    {
                        "image_id": "img_no_cache",
                        "image_path": "images/img1.jpg",
                        "mapping": {"mappings": []},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (cache_dir / "img1__gemini-3.5-flash-lite__B.json").write_text(
        json.dumps({"ok": True, "parsed": llm_analysis()}),
        encoding="utf-8",
    )
    # Fake manual annotation file must never be consulted by the demo index.
    ann = tmp_path / "annotations"
    ann.mkdir()
    (ann / "dev_annotations.json").write_text(
        json.dumps({"images": {"img_no_cache": {"image_id": "img_no_cache"}}}),
        encoding="utf-8",
    )
    source_code = Path(demo_index.__file__).read_text(encoding="utf-8")
    assert "dev_annotations" not in source_code

    index = demo_index.DemoEvidenceIndex()
    hit = index.lookup(img_bytes)
    assert hit is not None
    assert hit["cv_row"]["image_id"] == "img1"
    assert hit["source"] == demo_index.DEMO_SOURCE
    assert index.lookup(img_bytes[:-1] + b"\x00") is None
    assert index.lookup(VALID_IMG2) is None


def test_demo_match_is_marked_demo_and_never_calls_runners():
    def forbidden(*_a, **_kw):
        raise AssertionError("runners must not be called in demo mode")

    result, availability = assess_photo_hybrid(
        photo_id="ph_demo",
        image_bytes=VALID_IMG,
        photo=VALID_PHOTO,
        mode="demo",
        cv_runner=forbidden,
        llm_runner=forbidden,
        demo_lookup=fixture_lookup,
    )
    assert result["processing_status"] == "demo"
    assert availability["demo_mode"] is True
    assert availability["demo_source"] == demo_index.DEMO_SOURCE
    assert result["model_versions"]["cv_pipeline"] == "p06_cached_cv_rows"
    assert result["model_versions"]["llm_provider"] == "offline_cache_demo"
    assert "offline_demo_cached_evidence_not_fresh_ai" in result["warnings"]
    items = result["primary_findings"] + result["additional_candidates"]
    assert items
    for item in items:
        assert "offline_demo_cached_evidence" in item["reason_codes"]
        assert item["provenance"].get("demo") is True
        assert item["provenance"].get("offline_cache") is True


def test_demo_miss_fails_honestly_without_fabrication():
    result, availability = assess_photo_hybrid(
        photo_id="ph_miss",
        image_bytes=VALID_IMG,
        photo=VALID_PHOTO,
        mode="demo",
        demo_lookup=lambda _b: None,
    )
    assert result["processing_status"] == "failed"
    assert result["primary_findings"] == []
    assert result["additional_candidates"] == []
    assert result["conflicts"] == []
    assert result["rejected_candidates"] == []
    assert result["processing_errors"] == ["demo_no_cached_evidence_for_image_sha256"]
    assert availability["demo_source"] is None
    assert availability["cv_available"] is False


def test_demo_lookup_error_is_contained_as_failed():
    def broken_lookup(_b):
        raise RuntimeError("cache corrupted")

    result, _ = assess_photo_hybrid(
        photo_id="ph_err",
        image_bytes=VALID_IMG,
        photo=VALID_PHOTO,
        mode="demo",
        demo_lookup=broken_lookup,
    )
    assert result["processing_status"] == "failed"
    assert result["processing_errors"] == ["demo_no_cached_evidence_for_image_sha256"]


def test_demo_real_index_miss_for_generated_image():
    evidence = demo_index.find_demo_evidence(VALID_IMG)
    assert evidence is None
    res = run_hybrid_assessment(
        [("ph_random", VALID_IMG, VALID_PHOTO)], assessment_id="2" * 32, mode="demo"
    )
    assert res["processing_status"] == "failed"
    assert res["demo"] is True
    assert res["processing_errors"] == ["demo_no_cached_evidence_for_image_sha256"]
    HybridAssessmentResponse.model_validate(res)


def _local_demo_source() -> dict | None:
    root = Path(__file__).resolve().parent
    rows_path = root / "eval_results_parts_mapping" / "results.json"
    if not rows_path.is_file():
        return None
    rows = json.loads(rows_path.read_text(encoding="utf-8")).get("results", [])
    for row in rows:
        if row.get("image_id") == "adqval_vehide_14012020_161902image417059":
            image_path = root / row.get("image_path", "")
            if image_path.is_file():
                return {"bytes": image_path.read_bytes()}
    return None


@pytest.mark.skipif(_local_demo_source() is None, reason="local demo dataset/cache not present")
def test_demo_real_cache_sha256_match_if_dataset_present():
    data = _local_demo_source()["bytes"]
    photo = inspect_photo(data)
    res = run_hybrid_assessment(
        [("ph_real_demo", data, photo)], assessment_id="3" * 32, mode="demo"
    )
    assert res["processing_status"] == "demo"
    assert res["demo"] is True
    assert res["source_availability"]["demo_source"].startswith("sha256_match:")
    photo_res = res["photos"][0]
    assert photo_res["primary_findings"] or photo_res["additional_candidates"] or photo_res["conflicts"]
    HybridAssessmentResponse.model_validate(res)


# ---------------------------------------------------------------------------
# CV-only and hybrid modes
# ---------------------------------------------------------------------------


def test_cv_only_uses_cv_and_never_calls_llm():
    def llm_forbidden(_b):
        raise AssertionError("LLM must not be called in cv_only mode")

    res = run_hybrid_assessment(
        [("ph_cv", VALID_IMG, VALID_PHOTO)],
        assessment_id="4" * 32,
        mode="cv_only",
        cv_runner=cv_runner_ok(),
        llm_runner=llm_forbidden,
    )
    assert res["processing_status"] == "ok"
    assert res["source_availability"]["cv_available"] is True
    assert res["source_availability"]["llm_available"] is False
    assert res["source_availability"]["llm_error"] is None
    assert res["model_versions"]["llm_provider"] is None
    assert res["model_versions"]["llm_mode"] is None
    photo = res["photos"][0]
    assert photo["processing_status"] == "ok"
    assert photo["primary_findings"] == []
    assert len(photo["additional_candidates"]) == 1
    assert "cv_only_mode_no_llm_requested" not in photo["processing_errors"]
    assert "cv_only_mode" in photo["warnings"]
    item = photo["additional_candidates"][0]
    assert item["bbox_xyxy"] == [10, 10, 100, 100]
    assert "cv_only_evidence" in item["reason_codes"]
    assert item["repair_cost"] is None
    HybridAssessmentResponse.model_validate(res)


def test_cv_only_no_damage_is_ok_without_findings():
    res = run_hybrid_assessment(
        [("ph_cv0", VALID_IMG, VALID_PHOTO)],
        assessment_id="5" * 32,
        mode="cv_only",
        cv_runner=cv_runner_ok(damages=[]),
    )
    photo = res["photos"][0]
    assert res["processing_status"] == "ok"
    assert photo["primary_findings"] == []
    assert photo["additional_candidates"] == []
    assert photo["conflicts"] == []
    assert photo["rejected_candidates"] == []
    assert res["needs_user_confirmation"] is False


def test_hybrid_requires_external_ai_flag_and_explicit_consent(monkeypatch):
    def llm_forbidden(_b):
        raise AssertionError("LLM must not be called without flag+consent")

    # external-AI flag off (default)
    res = run_hybrid_assessment(
        [("ph_h1", VALID_IMG, VALID_PHOTO)],
        assessment_id="6" * 32,
        mode="hybrid",
        consent_external_ai=True,
        allow_external_ai=None,
        cv_runner=cv_runner_ok(),
        llm_runner=llm_forbidden,
    )
    assert res["processing_status"] == "partial"
    assert res["source_availability"]["llm_error"] == "external_ai_disabled"
    assert "external_ai_disabled" in res["processing_errors"]
    assert len(res["photos"][0]["additional_candidates"]) == 1  # CV preserved

    # flag on, consent missing
    monkeypatch.setenv("AVTOBOT_EXTERNAL_AI_ENABLED", "1")
    res = run_hybrid_assessment(
        [("ph_h2", VALID_IMG, VALID_PHOTO)],
        assessment_id="7" * 32,
        mode="hybrid",
        consent_external_ai=False,
        cv_runner=cv_runner_ok(),
        llm_runner=llm_forbidden,
    )
    assert res["processing_status"] == "partial"
    assert res["source_availability"]["llm_error"] == "external_ai_consent_required"
    assert "external_ai_consent_required" in res["processing_errors"]
    HybridAssessmentResponse.model_validate(res)


def test_hybrid_runs_cv_and_llm_parallel_branches():
    started = {"cv": threading.Event(), "llm": threading.Event()}

    def cv_runner(pid, _b, _p):
        started["cv"].set()
        assert started["llm"].wait(3.0), "LLM branch did not start in parallel"
        return CvRunResult(row=simple_row(pid), available=True)

    def llm_runner(_b):
        started["llm"].set()
        assert started["cv"].wait(3.0), "CV branch did not start in parallel"
        return LlmRunResult(
            True,
            analysis=llm_analysis(),
            provider="gemini",
            model_id="gemini-3.5-flash-lite",
        )

    res = run_hybrid_assessment(
        [("ph_par", VALID_IMG, VALID_PHOTO)],
        assessment_id="8" * 32,
        mode="hybrid",
        consent_external_ai=True,
        allow_external_ai=True,
        cv_runner=cv_runner,
        llm_runner=llm_runner,
    )
    assert res["processing_status"] == "ok"
    assert res["source_availability"]["cv_available"] is True
    assert res["source_availability"]["llm_available"] is True
    assert res["photos"][0]["primary_findings"][0]["confidence_status"] == "confirmed"


def test_hybrid_conflict_preserved_in_conflicts_bucket():
    res = run_hybrid_assessment(
        [("ph_conf", VALID_IMG, VALID_PHOTO)],
        assessment_id="9" * 32,
        mode="hybrid",
        consent_external_ai=True,
        allow_external_ai=True,
        cv_runner=cv_runner_ok(damages=[("dent", "front_bumper", [10, 10, 100, 100])]),
        llm_runner=llm_runner_ok(damages=[("scratch", "front bumper", "certain")]),
    )
    photo = res["photos"][0]
    assert res["processing_status"] == "ok"
    assert len(photo["conflicts"]) == 1
    conflict = photo["conflicts"][0]
    assert conflict["confidence_status"] == "uncertain"
    assert conflict["needs_user_confirmation"] is True
    assert conflict["evidence"]["cv_evidence_count"] >= 1
    assert conflict["evidence"]["llm_evidence_count"] >= 1
    assert "conflict_never_auto_resolved" in conflict["reason_codes"]
    assert photo["needs_user_confirmation"] is True


def test_hybrid_no_damage_returns_ok_without_fabrication():
    res = run_hybrid_assessment(
        [("ph_clean", VALID_IMG, VALID_PHOTO)],
        assessment_id="a1" * 16,
        mode="hybrid",
        consent_external_ai=True,
        allow_external_ai=True,
        cv_runner=cv_runner_ok(damages=[]),
        llm_runner=llm_runner_ok(damages=[], damage_present="no"),
    )
    photo = res["photos"][0]
    assert res["processing_status"] == "ok"
    assert photo["primary_findings"] == []
    assert photo["additional_candidates"] == []
    assert photo["conflicts"] == []
    assert res["needs_user_confirmation"] is False


# ---------------------------------------------------------------------------
# Fault tolerance
# ---------------------------------------------------------------------------


def test_hybrid_cv_unavailable_keeps_llm_partial():
    res = run_hybrid_assessment(
        [("ph_nocv", VALID_IMG, VALID_PHOTO)],
        assessment_id="b1" * 16,
        mode="hybrid",
        consent_external_ai=True,
        allow_external_ai=True,
        cv_runner=lambda pid, b, p: CvRunResult(
            row={"image_id": pid}, available=False, errors=["cv_model_unavailable"]
        ),
        llm_runner=llm_runner_ok(),
    )
    assert res["processing_status"] == "partial"
    assert res["source_availability"]["cv_available"] is False
    assert res["source_availability"]["cv_error"] == "cv_model_unavailable"
    assert res["source_availability"]["llm_available"] is True
    assert "cv_model_unavailable" in res["processing_errors"]
    photo = res["photos"][0]
    assert len(photo["primary_findings"]) == 1
    finding = photo["primary_findings"][0]
    assert finding["confidence_status"] == "uncertain"
    assert "cv_unavailable" in finding["reason_codes"]
    assert finding["bbox_xyxy"] is None
    HybridAssessmentResponse.model_validate(res)


@pytest.mark.parametrize(
    "error_code",
    [
        "llm_timeout",
        "llm_quota_or_rate_limit",
        "llm_invalid_response",
        "llm_missing_api_key",
        "llm_paid_model_refused",
    ],
)
def test_hybrid_llm_unavailable_keeps_cv_partial(error_code):
    res = run_hybrid_assessment(
        [("ph_nollm", VALID_IMG, VALID_PHOTO)],
        assessment_id="c1" * 16,
        mode="hybrid",
        consent_external_ai=True,
        allow_external_ai=True,
        cv_runner=cv_runner_ok(),
        llm_runner=lambda _b: LlmRunResult(
            False, error=error_code, provider="gemini", model_id="gemini-3.5-flash-lite"
        ),
    )
    assert res["processing_status"] == "partial"
    assert res["source_availability"]["cv_available"] is True
    assert res["source_availability"]["llm_available"] is False
    assert res["source_availability"]["llm_error"] == error_code
    assert error_code in res["processing_errors"]
    photo = res["photos"][0]
    assert len(photo["additional_candidates"]) == 1
    assert "llm_source_unavailable" in photo["warnings"]
    HybridAssessmentResponse.model_validate(res)


def test_hybrid_both_sources_unavailable_fails_without_fabrication():
    res = run_hybrid_assessment(
        [("ph_both", VALID_IMG, VALID_PHOTO)],
        assessment_id="d1" * 16,
        mode="hybrid",
        consent_external_ai=True,
        allow_external_ai=True,
        cv_runner=lambda pid, b, p: CvRunResult(row={}, available=False, errors=["cv_model_unavailable"]),
        llm_runner=lambda _b: LlmRunResult(False, error="llm_timeout"),
    )
    assert res["processing_status"] == "failed"
    photo = res["photos"][0]
    assert photo["processing_status"] == "failed"
    assert photo["primary_findings"] == []
    assert photo["additional_candidates"] == []
    assert photo["needs_user_confirmation"] is False
    assert set(res["processing_errors"]) == {"cv_model_unavailable", "llm_timeout"}
    assert res["source_availability"]["cv_available"] is False
    assert res["source_availability"]["llm_available"] is False
    HybridAssessmentResponse.model_validate(res)


def test_cv_only_cv_unavailable_fails():
    res = run_hybrid_assessment(
        [("ph_cvf", VALID_IMG, VALID_PHOTO)],
        assessment_id="e1" * 16,
        mode="cv_only",
        cv_runner=lambda pid, b, p: CvRunResult(row={}, available=False, errors=["cv_model_unavailable"]),
    )
    assert res["processing_status"] == "failed"
    assert res["photos"][0]["processing_errors"] == ["cv_model_unavailable"]
    assert res["source_availability"]["cv_error"] == "cv_model_unavailable"
    assert res["processing_errors"] == ["cv_model_unavailable"]


def test_hybrid_llm_exception_is_contained(monkeypatch):
    def broken_llm(_b):
        raise RuntimeError("socket reset")

    res = run_hybrid_assessment(
        [("ph_exc", VALID_IMG, VALID_PHOTO)],
        assessment_id="f1" * 16,
        mode="hybrid",
        consent_external_ai=True,
        allow_external_ai=True,
        cv_runner=cv_runner_ok(),
        llm_runner=broken_llm,
    )
    assert res["processing_status"] == "partial"
    assert res["source_availability"]["llm_error"] == "llm_unavailable"
    assert len(res["photos"][0]["additional_candidates"]) == 1


def test_default_cv_runner_reports_missing_models_without_raising(monkeypatch):
    class MissingModelDetector:
        def analyze(self, image_bytes, photo):
            raise RuntimeError("model_file_missing")

    monkeypatch.setattr(hybrid_pipeline, "get_cv_detector", lambda: MissingModelDetector())
    result = default_cv_runner("ph_m", VALID_IMG, VALID_PHOTO)
    assert result.available is False
    assert result.errors == ["cv_pipeline_error"]
    assert result.row["mapping"] is None

    from types import SimpleNamespace

    class FusionUnavailableDetector:
        def analyze(self, image_bytes, photo):
            return SimpleNamespace(
                warnings=[],
                fusion_analysis=None,
                parts_analysis=None,
                mapping_result=None,
                parts_available=False,
                fusion_error="model_file_missing",
                parts_error=None,
            )

    monkeypatch.setattr(hybrid_pipeline, "get_cv_detector", lambda: FusionUnavailableDetector())
    result = default_cv_runner("ph_m2", VALID_IMG, VALID_PHOTO)
    assert result.available is False
    assert result.errors == ["cv_model_unavailable"]
    assert result.row["mapping"] is None
    assert result.row["parts"] is None


def test_default_llm_runner_missing_or_invalid_or_paid_key_no_network(monkeypatch):
    res = default_llm_runner(VALID_IMG)
    assert res.available is False
    assert res.error == "llm_missing_api_key"

    monkeypatch.setenv("P07_GEMINI_API_KEY", "short")
    res = default_llm_runner(VALID_IMG)
    assert res.available is False
    assert res.error == "llm_invalid_api_key_config"

    monkeypatch.setenv("P07_GEMINI_API_KEY", "test_key_1234567890")
    monkeypatch.setenv("AVTOBOT_HYBRID_LLM_MODEL", "gpt-4o-paid")
    res = default_llm_runner(VALID_IMG)
    assert res.available is False
    assert res.error == "llm_paid_model_refused"


def test_default_llm_runner_handles_malformed_timeout_and_quota_results(monkeypatch):
    from vision_llm_providers import ProviderCallResult

    monkeypatch.setenv("P07_GEMINI_API_KEY", "test_key_1234567890")

    class FakeProvider:
        def __init__(self, error_kind):
            self.error_kind = error_kind

        def generate_structured(self, images, prompt, response_model, *, mode):
            return ProviderCallResult(
                ok=False,
                parsed=None,
                provider="gemini",
                model_id="gemini-3.5-flash-lite",
                mode=mode,
                latency_ms=1.0,
                attempts=1,
                error_kind=self.error_kind,
                valid_json=False,
                valid_schema=False,
            )

    for kind, expected in (
        ("invalid_json", "llm_invalid_response"),
        ("timeout", "llm_timeout"),
        ("rate_limit", "llm_quota_or_rate_limit"),
    ):
        monkeypatch.setattr(
            hybrid_pipeline, "create_provider", lambda *a, _k=kind, **kw: FakeProvider(_k)
        )
        res = default_llm_runner(VALID_IMG)
        assert res.available is False
        assert res.error == expected


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("timeout", "llm_timeout"),
        ("deadline_exceeded", "llm_timeout"),
        ("rate_limit", "llm_quota_or_rate_limit"),
        ("quota_exhausted_429", "llm_quota_or_rate_limit"),
        ("invalid_json", "llm_invalid_response"),
        ("schema_validation_error", "llm_invalid_response"),
        ("http_401", "llm_auth_or_quota_error"),
        ("network_error", "llm_unavailable"),
        ("weird", "llm_request_failed"),
    ],
)
def test_llm_error_kind_mapping(kind, expected):
    assert map_llm_error_kind(kind) == expected


@pytest.mark.parametrize("mode", ["demo", "cv_only", "hybrid"])
def test_quality_gate_requests_new_photo_without_running_sources(mode):
    def forbidden(*_a, **_kw):
        raise AssertionError("sources must not run for rejected photo")

    photo = inspect_photo(LOW_RES_IMG)
    result, availability = assess_photo_hybrid(
        photo_id="ph_low",
        image_bytes=LOW_RES_IMG,
        photo=photo,
        mode=mode,
        cv_runner=forbidden,
        llm_runner=forbidden,
        demo_lookup=forbidden,
    )
    assert result["processing_status"] == "needs_new_photo"
    assert result["needs_additional_photos"] is True
    assert result["photo_quality"]["quality_gate_ok"] is False
    assert availability["cv_error"] == "not_run_quality_gate_rejected"
    assert result["photo_quality"]["warnings"] == ["resolution_too_low"]


# ---------------------------------------------------------------------------
# Multi-photo assessment-level behavior
# ---------------------------------------------------------------------------


def test_multi_photo_possible_duplicates_never_merged_or_summed():
    res = run_hybrid_assessment(
        [
            ("ph_one", VALID_IMG, VALID_PHOTO),
            ("ph_two", VALID_IMG2, inspect_photo(VALID_IMG2)),
        ],
        assessment_id="a2" * 16,
        mode="hybrid",
        consent_external_ai=True,
        allow_external_ai=True,
        cv_runner=cv_runner_ok(),
        llm_runner=llm_runner_ok(),
    )
    assert res["processing_status"] == "ok"
    assert len(res["photos"]) == 2
    assert res["cross_photo_links"], "same part/type on two photos should be linked"
    link = res["cross_photo_links"][0]
    assert link["relation"] == "possible_duplicate"
    assert link["needs_user_decision"] is True
    assert link["user_decision"] is None
    assert "no_automatic_damage_merge_or_summing" in link["basis"]
    assert {link["photo_id_a"], link["photo_id_b"]} == {"ph_one", "ph_two"}
    ids = [c["damage_id"] for p in res["photos"] for c in p["primary_findings"]]
    assert len(ids) == len(set(ids)) == 2
    assert res["needs_user_confirmation"] is True
    # Both photos' damages stay as separate pricing-prep entries.
    assert len(res["pricing_prep"]["confirmed_damages"]) == 2
    HybridAssessmentResponse.model_validate(res)


def test_multi_photo_demo_mixed_match_reports_partial():
    def lookup(data: bytes):
        return multi_bucket_evidence() if data == VALID_IMG else None

    res = run_hybrid_assessment(
        [
            ("ph_match", VALID_IMG, VALID_PHOTO),
            ("ph_uncached", VALID_IMG2, inspect_photo(VALID_IMG2)),
        ],
        assessment_id="b2" * 16,
        mode="demo",
        demo_lookup=lookup,
    )
    assert res["processing_status"] == "partial"
    assert res["demo"] is True
    assert res["photos"][0]["processing_status"] == "demo"
    assert res["photos"][1]["processing_status"] == "failed"
    assert "demo_no_cached_evidence_for_image_sha256" in res["processing_errors"]
    assert res["source_availability"]["demo_source"] == demo_index.DEMO_SOURCE
    HybridAssessmentResponse.model_validate(res)


# ---------------------------------------------------------------------------
# HITL store (separation of AI evidence, corrections, final assessment)
# ---------------------------------------------------------------------------


def test_hitl_actions_preserve_ai_evidence_and_audit_trail(tmp_path):
    payload = make_api_payload()
    snapshot = copy.deepcopy(payload)
    assessment_id, token = hitl_store.create_entry(payload, store_dir=tmp_path)
    assert re.match(r"^[A-Za-z0-9_-]+$", assessment_id)
    entry_file = tmp_path / f"{assessment_id}.json"
    raw = json.loads(entry_file.read_text(encoding="utf-8"))
    assert "owner_token" not in raw
    assert raw["owner_token_hash"]

    photo_id = payload["photos"][0]["photo_id"]
    primary = payload["photos"][0]["primary_findings"]
    additional = payload["photos"][0]["additional_candidates"]
    claim_a = primary[0]["damage_id"]
    claim_b = next(
        c["damage_id"]
        for c in primary
        if c["damage_id"] != claim_a
    )
    claim_reject = additional[0]["damage_id"]

    actions = [
        {"action": "confirm", "photo_id": photo_id, "damage_id": claim_a},
        {"action": "change_side", "photo_id": photo_id, "damage_id": claim_a, "new_value": "left"},
        {"action": "change_type", "photo_id": photo_id, "damage_id": claim_a, "new_value": "scratch"},
        {"action": "change_part", "photo_id": photo_id, "damage_id": claim_b, "new_value": "front fender"},
        {"action": "reject", "photo_id": photo_id, "damage_id": claim_reject, "comment": "не повреждение"},
        {
            "action": "add_damage",
            "photo_id": photo_id,
            "new_damage": {"damage_type": "crack", "vehicle_part": "front_glass", "side": "left"},
        },
        {"action": "request_new_photo", "photo_id": photo_id},
    ]
    for action in actions:
        entry = hitl_store.add_action(assessment_id, action, token, store_dir=tmp_path)

    # Original AI evidence is byte-for-byte unchanged.
    assert entry["ai_result"] == snapshot
    # Corrections appended with audit metadata (not expert ground truth).
    assert [c["seq"] for c in entry["corrections"]] == list(range(1, len(actions) + 1))
    assert all(c["is_expert_ground_truth"] is False for c in entry["corrections"])
    assert entry["meta"]["user_corrections_are_ground_truth"] is False
    assert entry["meta"]["used_for_model_training"] is False

    final = entry["final"]
    final_items = final["photos"][0]["primary_findings"] + final["photos"][0]["additional_candidates"]
    changed = next(c for c in final_items if c["damage_id"] == claim_a)
    assert changed["user_status"] == "corrected_by_user"
    assert changed["damage_type"] == "scratch"
    assert changed["side"] == "left"
    assert changed["user_overrides"]["original_damage_type"] == "dent"
    assert changed["user_overrides"]["original_side"] == "unspecified"
    assert changed["side"] == "left"
    assert changed["needs_user_confirmation"] is False

    part_changed = next(c for c in final_items if c["damage_id"] == claim_b)
    assert part_changed["vehicle_part"] == "front_fender"
    assert part_changed["user_overrides"]["original_vehicle_part"] is not None

    rejected = next(c for c in final_items if c["damage_id"] == claim_reject)
    assert rejected["user_status"] == "rejected_by_user"
    rejected_confirmed_ids = {
        d["damage_id"] for d in final["pricing_prep"]["confirmed_damages"]
    }
    assert claim_reject not in rejected_confirmed_ids

    added = next(
        c for c in final["photos"][0]["additional_candidates"]
        if str(c["damage_id"]).startswith("user:")
    )
    assert added["user_status"] == "added_by_user"
    assert added["provenance"]["source"] == "user"
    assert added["provenance"]["is_expert_ground_truth"] is False
    assert added["bbox_xyxy"] is None
    assert added["repair_cost"] is None
    assert added["is_calibrated_probability"] is False
    assert added["confidence_status"] == "uncertain"

    assert final["photos"][0]["needs_additional_photos"] is True
    assert final["needs_additional_photos"] is True
    assert final["user_review"]["reviewed"] is True
    assert final["user_review"]["is_expert_ground_truth"] is False
    assert final["user_review"]["used_for_model_training"] is False

    # Reload verifies persisted state.
    reloaded = hitl_store.load_entry(assessment_id, token, store_dir=tmp_path)
    assert reloaded["final"]["user_review"]["corrections_count"] == len(actions)


def test_hitl_cross_photo_link_resolution(tmp_path):
    payload = run_hybrid_assessment(
        [
            ("ph_m1", VALID_IMG, VALID_PHOTO),
            ("ph_m2", VALID_IMG2, inspect_photo(VALID_IMG2)),
        ],
        assessment_id="c2" * 16,
        mode="demo",
        demo_lookup=fixture_lookup,
    )
    assessment_id, token = hitl_store.create_entry(payload, store_dir=tmp_path)
    link = payload["cross_photo_links"][0]
    entry = hitl_store.add_action(
        assessment_id,
        {
            "action": "resolve_cross_photo_link",
            "photo_id": link["photo_id_a"],
            "link_id": link["link_id"],
            "new_value": "merge",
            "comment": "same dent",
        },
        token,
        store_dir=tmp_path,
    )
    final_link = entry["final"]["cross_photo_links"][0]
    assert final_link["user_decision"] == "merge"
    assert final_link["needs_user_decision"] is False
    # Original link stays undecided in the immutable AI snapshot.
    assert entry["ai_result"]["cross_photo_links"][0]["user_decision"] is None
    # Damages themselves are not auto-merged/summed by the link decision.
    assert len(entry["final"]["pricing_prep"]["confirmed_damages"]) == len(
        entry["ai_result"]["pricing_prep"]["confirmed_damages"]
    )


def test_hitl_auth_errors_and_invalid_actions(tmp_path):
    payload = make_api_payload()
    assessment_id, token = hitl_store.create_entry(payload, store_dir=tmp_path)
    assert hitl_store.load_entry(assessment_id, token, store_dir=tmp_path)

    with pytest.raises(hitl_store.UnauthorizedAccess):
        hitl_store.load_entry(assessment_id, "wrong-token", store_dir=tmp_path)
    with pytest.raises(hitl_store.UnauthorizedAccess):
        hitl_store.add_action(
            assessment_id,
            {"action": "request_new_photo", "photo_id": payload["photos"][0]["photo_id"]},
            "wrong-token",
            store_dir=tmp_path,
        )
    with pytest.raises(hitl_store.AssessmentNotFound):
        hitl_store.load_entry("missing123", token, store_dir=tmp_path)
    with pytest.raises(hitl_store.InvalidAction):
        hitl_store.load_entry("../../etc/passwd", token, store_dir=tmp_path)
    with pytest.raises(hitl_store.InvalidAction):
        hitl_store.create_entry(payload, assessment_id="../evil", store_dir=tmp_path)

    photo_id = payload["photos"][0]["photo_id"]
    for bad in (
        {"action": "drop_tables", "photo_id": photo_id},
        {"action": "confirm", "photo_id": photo_id},
        {"action": "change_side", "photo_id": photo_id, "damage_id": "x", "new_value": "up"},
        {"action": "change_part", "photo_id": photo_id, "damage_id": "x", "new_value": "part;DROP"},
        {"action": "add_damage", "photo_id": photo_id, "new_damage": {"damage_type": "dent"}},
        {"action": "resolve_cross_photo_link", "photo_id": photo_id, "link_id": "lnk", "new_value": "auto"},
    ):
        with pytest.raises(hitl_store.InvalidAction):
            hitl_store.add_action(assessment_id, bad, token, store_dir=tmp_path)


# ---------------------------------------------------------------------------
# Pricing-prep contract (no prices, no norm-hours, no materials)
# ---------------------------------------------------------------------------


def test_pricing_prep_contract_has_no_invented_prices():
    res = run_hybrid_assessment(
        [
            ("ph_p1", VALID_IMG, VALID_PHOTO),
            ("ph_p2", VALID_IMG2, inspect_photo(VALID_IMG2)),
        ],
        assessment_id="d2" * 16,
        mode="demo",
        vehicle={
            "make": "Toyota",
            "model": "Camry",
            "year": 2020,
            "generation": "XV70",
            "modification": "2.5",
            "region": "RU",
        },
        demo_lookup=fixture_lookup,
    )
    prep = res["pricing_prep"]
    assert prep["contract_version"] == CONTRACT_VERSION
    assert prep["vehicle"]["make"] == "Toyota"
    assert prep["vehicle"]["year"] == 2020
    assert prep["repair_cost"] is None
    assert prep["note"] == "pricing_engine_not_implemented_no_prices_or_norm_hours"
    assert prep["needs_additional_diagnostics"] is True
    assert prep["body_parts"]
    assert prep["confirmed_damages"]
    for damage in prep["confirmed_damages"]:
        assert damage["is_expert_ground_truth"] is False
        assert "damage_id" in damage and "vehicle_part" in damage
        assert "vehicle_part" in damage and "damage_type" in damage
    for op in prep["assumed_repair_operations"]:
        assert op["is_final"] is False
        assert op["requires_inspection"] is True
        assert op["basis"]
        assert op["operation"] in {
            "body_repair_assumed_pending_inspection",
            "panel_or_glass_repair_assumed_pending_inspection",
            "glass_replacement_assumed_pending_inspection",
            "lamp_assembly_replacement_assumed_pending_inspection",
            "part_replacement_assumed_pending_inspection",
            "structural_inspection_required",
            "wheel_or_tire_inspection_required",
            "diagnostics_required",
        }
    serialized = json.dumps(prep, ensure_ascii=False).lower()
    for forbidden in ("rub", "₽", "labor", "labour", "material_cost", "material cost"):
        assert forbidden not in serialized

    def collect_keys(obj):
        keys = set()
        if isinstance(obj, dict):
            for k, v in obj.items():
                keys.add(str(k).lower())
                keys |= collect_keys(v)
        elif isinstance(obj, list):
            for item in obj:
                keys |= collect_keys(item)
        return keys

    found_keys = collect_keys(prep)
    for forbidden_key in (
        "price",
        "prices",
        "labor_cost",
        "labour_cost",
        "material_cost",
        "norm_hours",
        "estimated_cost",
        "total_cost",
    ):
        assert forbidden_key not in found_keys
    assert prep.get("repair_cost") is None

    empty_prep = build_pricing_prep(
        {"photos": [], "vehicle": None, "cross_photo_links": []}
    )
    assert empty_prep["confirmed_damages"] == []
    assert empty_prep["needs_additional_diagnostics"] is True
    assert "no_confirmed_damage_units" in empty_prep["diagnostics_reasons"]
    assert empty_prep["repair_cost"] is None


# ---------------------------------------------------------------------------
# HTTP API: auth, upload validation, limits, timeout, CORS, HITL flow
# ---------------------------------------------------------------------------


def test_v3_requires_mode_and_allowed_modes(monkeypatch):
    enable_hybrid(monkeypatch)
    resp = client.post(
        "/v3/assessment",
        files=[("photos", ("car.jpg", VALID_IMG, "image/jpeg"))],
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "mode_required_or_not_supported"

    resp = client.post(
        "/v3/assessment",
        files=[("photos", ("car.jpg", VALID_IMG, "image/jpeg"))],
        data={"mode": "legacy"},
    )
    assert resp.status_code == 400

    monkeypatch.setenv("AVTOBOT_HYBRID_MODES", "demo")
    resp = client.post(
        "/v3/assessment",
        files=[("photos", ("car.jpg", VALID_IMG, "image/jpeg"))],
        data={"mode": "cv_only"},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "mode_not_allowed"


def test_v3_demo_assessment_and_hitl_review_flow(monkeypatch):
    enable_hybrid(monkeypatch)
    monkeypatch.setattr(hybrid_pipeline, "find_demo_evidence", lambda _b: multi_bucket_evidence())

    resp = client.post(
        "/v3/assessment",
        files=[
            ("photos", ("car1.jpg", VALID_IMG, "image/jpeg")),
            ("photos", ("car2.jpg", VALID_IMG2, "image/jpeg")),
        ],
        data={"mode": "demo", "vehicle_json": json.dumps({"make": "Lada", "model": "Vesta", "year": 2019})},
    )
    assert resp.status_code == 200
    created = resp.json()
    token = created["owner_token"]
    assessment_id = created["assessment_id"]
    assert created["processing_status"] == "demo"
    assert created["contract_version"] == CONTRACT_VERSION
    assert created["demo"] is True
    assert created["repair_cost"] is None
    assert "Стоимость" not in json.dumps(created, ensure_ascii=False)  # no cost invention
    photo_ids = [p["photo_id"] for p in created["photos"]]
    assert all(re.match(r"^ph_[0-9a-f]{12}$", pid) for pid in photo_ids)
    assert len(created["cross_photo_links"]) >= 1
    assert created["pricing_prep"]["vehicle"]["make"] == "Lada"
    assert created["source_availability"]["demo_source"] == demo_index.DEMO_SOURCE
    assert created["owner_token"]

    url = f"/v3/assessment/{assessment_id}"
    assert client.get(url).status_code == 403
    wrong = client.get(url, headers={"X-Assessment-Token": "wrong"})
    assert wrong.status_code == 403
    assert wrong.json()["detail"] == "invalid_assessment_token"
    got = client.get(url, headers={"X-Assessment-Token": token})
    assert got.status_code == 200
    assert "owner_token" not in got.json()
    assert len(got.json()["photos"]) == 2

    review_url = f"{url}/review"
    first = created["photos"][0]
    claim = first["primary_findings"][0]
    assert client.post(review_url, json={"action": "confirm", "photo_id": first["photo_id"], "damage_id": claim["damage_id"]}).status_code == 403
    assert client.post(
        review_url,
        json={"action": "confirm", "photo_id": first["photo_id"], "damage_id": claim["damage_id"]},
        headers={"X-Assessment-Token": "wrong"},
    ).status_code == 403

    def review(action: dict):
        r = client.post(
            review_url,
            json=action,
            headers={"X-Assessment-Token": token},
        )
        assert r.status_code == 200, r.text
        return r.json()

    r1 = review(
        {"action": "confirm", "photo_id": first["photo_id"], "damage_id": claim["damage_id"]}
    )
    assert r1["original_ai_result"]["photos"][0]["primary_findings"][0].get("user_status") is None
    final_claim = next(
        c for c in r1["final_assessment"]["photos"][0]["primary_findings"]
        if c["damage_id"] == claim["damage_id"]
    )
    assert final_claim["user_status"] == "confirmed_by_user"
    assert r1["corrections"][-1]["action"] == "confirm"
    assert r1["meta"]["used_for_model_training"] is False

    reject_id = first["additional_candidates"][0]["damage_id"]
    r2 = review({"action": "reject", "photo_id": first["photo_id"], "damage_id": reject_id})
    assert reject_id not in {
        d["damage_id"] for d in r2["final_assessment"]["pricing_prep"]["confirmed_damages"]
    }
    assert next(
        c for c in r2["final_assessment"]["photos"][0]["additional_candidates"]
        if c["damage_id"] == reject_id
    )["user_status"] == "rejected_by_user"

    r3 = review(
        {"action": "change_part", "photo_id": first["photo_id"], "damage_id": claim["damage_id"], "new_value": "front fender"}
    )
    changed = next(
        c for c in r3["final_assessment"]["photos"][0]["primary_findings"]
        if c["damage_id"] == claim["damage_id"]
    )
    assert changed["vehicle_part"] == "front_fender"
    assert changed["user_overrides"]["original_vehicle_part"] == "front_bumper"

    r4 = review(
        {
            "action": "add_damage",
            "photo_id": first["photo_id"],
            "new_damage": {"damage_type": "crack", "vehicle_part": "front_glass", "side": "left"},
        }
    )
    assert any(
        str(c["damage_id"]).startswith("user:")
        for c in r4["final_assessment"]["photos"][0]["additional_candidates"]
    )

    r5 = review({"action": "request_new_photo", "photo_id": first["photo_id"]})
    assert r5["final_assessment"]["photos"][0]["needs_additional_photos"] is True
    assert r5["final_assessment"]["needs_additional_photos"] is True

    link = r5["final_assessment"]["cross_photo_links"][0]
    r6 = review(
        {
            "action": "resolve_cross_photo_link",
            "photo_id": link["photo_id_a"],
            "link_id": link["link_id"],
            "new_value": "split",
        }
    )
    assert r6["final_assessment"]["cross_photo_links"][0]["user_decision"] == "split"
    assert r6["original_ai_result"]["cross_photo_links"][0]["user_decision"] is None
    assert len(r6["corrections"]) == 6

    # Invalid action returns sanitized 422.
    bad = client.post(
        review_url,
        json={"action": "confirm", "photo_id": first["photo_id"], "damage_id": "nope"},
        headers={"X-Assessment-Token": token},
    )
    assert bad.status_code == 422
    assert bad.json()["detail"] == "invalid_review_action"


def test_v3_hybrid_api_external_ai_disabled_keeps_partial(monkeypatch):
    enable_hybrid(monkeypatch)
    llm_called = []
    monkeypatch.setattr(
        hybrid_pipeline,
        "default_cv_runner",
        lambda pid, b, p: CvRunResult(row=simple_row(pid), available=True),
    )

    def forbidden_llm(_b):
        llm_called.append(1)
        raise AssertionError("external AI must not be called when flag is off")

    monkeypatch.setattr(hybrid_pipeline, "default_llm_runner", forbidden_llm)
    resp = client.post(
        "/v3/assessment",
        files=[("photos", ("car.jpg", VALID_IMG, "image/jpeg"))],
        data={"mode": "hybrid", "consent_external_ai": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["processing_status"] == "partial"
    assert body["source_availability"]["llm_error"] == "external_ai_disabled"
    assert body["source_availability"]["cv_available"] is True
    assert body["photos"][0]["additional_candidates"]
    assert llm_called == []


def test_upload_validation_invalid_fake_mime_and_too_large(monkeypatch):
    enable_hybrid(monkeypatch)
    monkeypatch.setattr(app_module, "run_hybrid_assessment", fixture_run)

    def post(data, name="car.jpg", mime="image/jpeg", mode="demo"):
        return client.post(
            "/v3/assessment",
            files=[("photos", (name, data, mime))],
            data={"mode": mode},
        )

    assert post(b"fake", name="car.jpg", mime="image/jpeg").status_code == 422
    assert post(b"").json()["detail"] == "photo_0:empty_file"
    assert post(b"GIF89a").json()["detail"] == "photo_0:invalid_or_unsupported_image"
    big = post(b"x" * (3 * 1024 * 1024 + 1))
    assert big.status_code == 413
    assert big.json()["detail"] == "photo_0:file_too_large_or_too_many_pixels"
    bomb = post(fake_png_with_dimensions(6000, 6000), name="bomb.png", mime="image/png")
    assert bomb.status_code == 413
    assert bomb.json()["detail"] == "photo_0:file_too_large_or_too_many_pixels"


def test_upload_validation_too_many_photos_and_safe_filenames(monkeypatch):
    enable_hybrid(monkeypatch)
    monkeypatch.setattr(app_module, "run_hybrid_assessment", fixture_run)

    monkeypatch.setenv("AVTOBOT_MAX_PHOTOS", "1")
    resp = client.post(
        "/v3/assessment",
        files=[
            ("photos", ("a.jpg", VALID_IMG, "image/jpeg")),
            ("photos", ("b.jpg", VALID_IMG2, "image/jpeg")),
        ],
        data={"mode": "demo"},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"] == "too_many_photos"

    resp = client.post(
        "/v3/assessment",
        files=[("photos", ("../../evil path\\name.jpg", VALID_IMG, "image/jpeg"))],
        data={"mode": "demo"},
    )
    assert resp.status_code == 200
    photo_id = resp.json()["photos"][0]["photo_id"]
    assert re.match(r"^ph_[0-9a-f]{12}$", photo_id)
    assert "evil" not in json.dumps(resp.json())


def test_v3_api_key_auth_and_no_secret_leak(monkeypatch):
    secret = "super-secret-key-value-123"
    enable_hybrid(monkeypatch, AVTOBOT_HYBRID_API_KEY=secret)
    monkeypatch.setattr(app_module, "run_hybrid_assessment", fixture_run)

    files = [("photos", ("car.jpg", VALID_IMG, "image/jpeg"))]
    no_key = client.post("/v3/assessment", files=files, data={"mode": "demo"})
    assert no_key.status_code == 401
    bad_key = client.post(
        "/v3/assessment",
        files=files,
        data={"mode": "demo"},
        headers={"X-API-Key": "wrong"},
    )
    assert bad_key.status_code == 401
    assert secret not in bad_key.text
    ok = client.post(
        "/v3/assessment",
        files=files,
        data={"mode": "demo"},
        headers={"X-API-Key": secret},
    )
    assert ok.status_code == 200
    body_text = ok.text
    assert secret not in body_text
    assert "owner_token_hash" not in body_text
    assert "AVTOBOT_HYBRID_API_KEY" not in body_text
    assert ":\\" not in body_text
    assert "/tmp/" not in body_text
    # GET requires API key too; status endpoint never exposes it.
    aid = ok.json()["assessment_id"]
    assert client.get(f"/v3/assessment/{aid}").status_code == 401
    status_body = client.get("/v3/status").text
    assert secret not in status_body


def test_rate_limit_returns_429(monkeypatch):
    enable_hybrid(monkeypatch, AVTOBOT_RATE_LIMIT_PER_MINUTE="2")
    monkeypatch.setattr(app_module, "run_hybrid_assessment", fixture_run)
    files = [("photos", ("car.jpg", VALID_IMG, "image/jpeg"))]
    for _ in range(2):
        resp = client.post("/v3/assessment", files=files, data={"mode": "demo"})
        assert resp.status_code == 200
    limited = client.post("/v3/assessment", files=files, data={"mode": "demo"})
    assert limited.status_code == 429
    assert limited.json()["detail"] == "rate_limit_exceeded"
    assert int(limited.headers["Retry-After"]) >= 1


def test_concurrency_limit_returns_429(monkeypatch):
    enable_hybrid(monkeypatch, AVTOBOT_MAX_CONCURRENT="1")
    monkeypatch.setattr(app_module, "run_hybrid_assessment", fixture_run)
    sem = _get_semaphore()
    assert sem.acquire(blocking=False)
    try:
        resp = client.post(
            "/v3/assessment",
            files=[("photos", ("car.jpg", VALID_IMG, "image/jpeg"))],
            data={"mode": "demo"},
        )
    finally:
        sem.release()
    assert resp.status_code == 429
    assert resp.json()["detail"] == "concurrency_limit_reached"
    assert resp.headers.get("Retry-After") == "2"


def test_request_timeout_returns_504(monkeypatch):
    enable_hybrid(monkeypatch, AVTOBOT_REQUEST_TIMEOUT_S="0.5")
    release = threading.Event()

    def slow_run(*_a, **_kw):
        release.wait(timeout=5.0)
        return make_api_payload()

    monkeypatch.setattr(app_module, "run_hybrid_assessment", slow_run)
    started = time.perf_counter()
    try:
        resp = client.post(
            "/v3/assessment",
            files=[("photos", ("car.jpg", VALID_IMG, "image/jpeg"))],
            data={"mode": "demo"},
        )
    finally:
        release.set()
    elapsed = time.perf_counter() - started
    assert resp.status_code == 504
    assert resp.json()["detail"] == "processing_timeout"
    assert elapsed < 2.0


def test_cors_origins_explicit_only_subprocess():
    backend = str(Path(__file__).resolve().parent)
    code = (
        "import app\n"
        "from fastapi.middleware.cors import CORSMiddleware\n"
        "found = [m for m in app.app.user_middleware if m.cls is CORSMiddleware]\n"
        "print([m.kwargs.get('allow_origins') for m in found])\n"
    )
    env = os.environ.copy()
    env.pop("AVTOBOT_CORS_ORIGINS", None)
    env["AVTOBOT_CORS_ORIGINS"] = "http://localhost:5000, https://example.com/"
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=backend, env=env, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[['http://localhost:5000', 'https://example.com']]"

    env.pop("AVTOBOT_CORS_ORIGINS", None)
    out2 = subprocess.run(
        [sys.executable, "-c", code], cwd=backend, env=env, capture_output=True, text=True, timeout=60
    )
    assert out2.returncode == 0, out2.stderr
    assert out2.stdout.strip() == "[]"


def test_v3_invalid_vehicle_json_and_unknown_assessment(monkeypatch):
    enable_hybrid(monkeypatch)
    monkeypatch.setattr(app_module, "run_hybrid_assessment", fixture_run)
    resp = client.post(
        "/v3/assessment",
        files=[("photos", ("car.jpg", VALID_IMG, "image/jpeg"))],
        data={"mode": "demo", "vehicle_json": "{not json"},
    )
    assert resp.status_code == 422
    assert resp.json()["detail"] == "invalid_vehicle_json"

    missing = client.get(
        "/v3/assessment/" + "f" * 32,
        headers={"X-Assessment-Token": "token"},
    )
    assert missing.status_code == 404
    assert missing.json()["detail"] == "assessment_not_found"


def test_hybrid_api_never_returns_invalid_contract(monkeypatch):
    enable_hybrid(monkeypatch)

    def broken_run(photos, *, assessment_id, mode, vehicle=None, consent_external_ai=False):
        return {"processing_status": "made_up", "assessment_id": assessment_id}

    monkeypatch.setattr(app_module, "run_hybrid_assessment", broken_run)
    resp = client.post(
        "/v3/assessment",
        files=[("photos", ("car.jpg", VALID_IMG, "image/jpeg"))],
        data={"mode": "demo"},
    )
    assert resp.status_code == 500
    assert resp.json()["detail"] == "invalid_pipeline_response"


def test_pipeline_contract_validation_fallback_marks_failed():
    # Directly exercise the contract guard used by finalize nodes.
    bad = {
        "photo_id": "ph_bad",
        "processing_status": "demo",
        "photo_quality": None,
        "primary_findings": [{"unexpected": True}],
        "additional_candidates": [],
        "conflicts": [],
        "rejected_candidates": [],
        "needs_additional_photos": False,
        "needs_user_confirmation": False,
        "processing_errors": [],
        "processing_time_ms": 0.0,
        "pipeline_version": "p10.hybrid.v1",
        "model_versions": {},
        "warnings": [],
        "uncertainty": {},
    }
    validated = hybrid_pipeline._finalize_contract_result(bad, time.perf_counter())
    PhotoResult.model_validate(validated)
    assert validated["processing_status"] == "failed"
    assert validated["processing_errors"] == ["result_validation_failed"]
    assert validated["primary_findings"] == []
