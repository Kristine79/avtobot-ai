"""P0.7.1 live Gemini benchmark runner with per-request caching.

Key handling: reads ONLY P07_GEMINI_API_KEY from local python-backend/.env,
never prints the value, never uses legacy env keys. Uses existing P0.7
provider/prompt/guard/metrics modules. No paid models or fallbacks.

Cache: every billable response is saved atomically under
eval_results_multimodal/p071_live/cache/<model>/<mode>/<image>__<hash>.json;
reruns reuse cached responses and do not spend quota again. On 429 rate/quota
error the provider does not retry and the runner stops further requests.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from multimodal_benchmark import (  # noqa: E402
    OUT_DIR,
    analyze_cv_anchoring,
    load_dev_annotations,
    load_json,
    load_rows,
    run_mode_live,
    summarize_run_payload,
    write_json,
)
from vision_llm_providers import (  # noqa: E402
    ProviderCallResult,
    ProviderConfigurationError,
    GeminiVisionProvider,
    create_provider,
)
from vision_llm_schemas import VerificationResult, VisionAnalysis  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
LIVE_DIR = OUT_DIR / "p071_live"

# Chosen after live model-list probe + official free-tier documentation:
# most capable available free Flash and one free Flash-Lite.
FLASH_MODEL = "gemini-3.8-flash"
FLASH_LITE_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MODELS = [FLASH_MODEL, FLASH_LITE_MODEL]

PRIMARY3_IDS = [
    "drbimmer_F_Normal_FN_101",  # undamaged vehicle (CV has a false positive here)
    "ind_FC_1",  # multiple damaged parts
    "adqval_vehide_31012020_083907image520779",  # reflections / wrong or unassigned part
]

CACHE_VERSION = "p071.cache.v1"
TRANSIENT_NO_CACHE_ERRORS = {
    "rate_limited",
    "auth_or_region_denied",
    "model_or_endpoint_not_found",
    "bad_request",
    "timeout",
    "connection_error",
    "server_error",
    "http_error",
    "provider_error",
}

ACCOUNTING_NUMERIC_KEYS = [
    "attempts",
    "successful_calls",
    "failed_calls",
    "failed_attempts",
    "retries",
    "rate_limit_waits",
    "rate_limit_wait_seconds",
    "backoff_waits",
    "backoff_seconds",
    "json_parsed_responses",
    "invalid_json_responses",
    "schema_valid_responses",
    "schema_validation_failures",
    "usage_reported_responses",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "images_sent",
    "image_bytes_sent",
    "total_call_latency_ms",
]


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")[:120] or "x"


def load_local_p07_key() -> str:
    if not ENV_PATH.is_file():
        raise ProviderConfigurationError("local_env_file_missing")
    found = None
    for raw in ENV_PATH.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "P07_GEMINI_API_KEY":
            found = v.strip().strip('"').strip("'")
    if not found:
        raise ProviderConfigurationError("P07_GEMINI_API_KEY_missing_in_local_env")
    # Never print or persist the value.
    os.environ["P07_GEMINI_API_KEY"] = found
    return found


def probe_models(key: str, out_path: Path) -> dict[str, Any]:
    req = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
        headers={"x-goog-api-key": key},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = resp.status
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        result = {
            "ok": False,
            "http_status": exc.code,
            "error": body,
            "checked_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json(out_path, result)
        return result
    models = data.get("models") or []
    interesting = []
    for m in models:
        name = str(m.get("name", "")).replace("models/", "")
        if not any(x in name for x in ("gemini", "gemma")):
            continue
        if any(x in name for x in ("tts", "image", "embedding", "live", "audio", "transcribe", "robotics")):
            continue
        interesting.append(
            {
                "id": name,
                "display_name": m.get("displayName"),
                "supported_generation_methods": m.get("supportedGenerationMethods"),
                "input_token_limit": m.get("inputTokenLimit"),
                "output_token_limit": m.get("outputTokenLimit"),
            }
        )
    ids = {m["id"] for m in interesting}
    selected = {}
    for model_id in DEFAULT_MODELS:
        selected[model_id] = {
            "available": model_id in ids,
            "details": next((m for m in interesting if m["id"] == model_id), None),
            "free_tier_confirmed_by_docs_on": "2026-12-26",
        }
    result = {
        "ok": True,
        "http_status": status,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "total_models_returned": len(models),
        "interesting_text_vision_models": sorted(interesting, key=lambda x: x["id"]),
        "selected_models": selected,
        "notes": (
            "Model list confirms availability and generateContent support; free-tier pricing "
            "was verified from Google AI Studio pricing docs (2026-12-26). No billing enabled."
        ),
        "key_printed": False,
    }
    write_json(out_path, result)
    return result


def subset_annotations(annotations: dict[str, Any], image_ids: list[str]) -> dict[str, Any]:
    images = {}
    for image_id in image_ids:
        if image_id not in annotations["images"]:
            raise ValueError(f"image_not_in_annotations:{image_id}")
        images[image_id] = annotations["images"][image_id]
    return {"_meta": annotations["_meta"], "images": images}


def _snapshot_numeric(snap: dict[str, Any], key: str) -> float:
    value = snap.get(key)
    return float(value) if isinstance(value, (int, float)) else 0.0


def accounting_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    delta: dict[str, Any] = {}
    for key in ACCOUNTING_NUMERIC_KEYS:
        delta[key] = round(_snapshot_numeric(after, key) - _snapshot_numeric(before, key), 3)
    for key in ("errors", "returned_models"):
        b = before.get(key) or {}
        a = after.get(key) or {}
        diff = {}
        for k in sorted(set(a) | set(b)):
            d = int(a.get(k, 0)) - int(b.get(k, 0))
            if d:
                diff[k] = d
        delta[key] = diff
    return delta


def add_delta(acc: dict[str, Any], delta: dict[str, Any]) -> None:
    for key in ACCOUNTING_NUMERIC_KEYS:
        acc[key] = acc.get(key, 0.0) + float(delta.get(key, 0.0))
    for key in ("errors", "returned_models"):
        target = acc.setdefault(key, {})
        for k, v in (delta.get(key) or {}).items():
            target[k] = int(target.get(k, 0)) + int(v)


class _MergedAccounting:
    def __init__(self, wrapper: "CachedGeminiProvider") -> None:
        self.wrapper = wrapper

    def snapshot(self) -> dict[str, Any]:
        base = self.wrapper.real.accounting.snapshot()
        delta = {
            key: self.wrapper.cached_delta.get(key, 0.0)
            for key in ACCOUNTING_NUMERIC_KEYS
        }
        for key in ("errors", "returned_models"):
            delta[key] = self.wrapper.cached_delta.get(key, {})
        merged = copy.deepcopy(base)
        for key in ACCOUNTING_NUMERIC_KEYS:
            if key in {
                "rate_limit_wait_seconds",
                "backoff_seconds",
                "total_call_latency_ms",
            }:
                merged[key] = round(
                    _snapshot_numeric(base, key) + float(delta.get(key, 0.0)), 3
                )
            else:
                merged[key] = int(
                    round(_snapshot_numeric(base, key) + float(delta.get(key, 0.0)))
                )
        for key in ("errors", "returned_models"):
            combined = dict(base.get(key) or {})
            for k, v in (delta.get(key) or {}).items():
                combined[k] = int(combined.get(k, 0)) + int(v)
            merged[key] = combined
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            merged[key] = (
                int(merged.get(key, 0)) if merged.get("usage_reported_responses", 0) > 0 else None
            )
        calls = merged.get("successful_calls", 0) + merged.get("failed_calls", 0)
        merged["avg_call_latency_ms"] = (
            round(merged.get("total_call_latency_ms", 0.0) / calls, 2) if calls else None
        )
        merged["cache_hits"] = self.wrapper.cache_hits
        merged["cache_misses_new_requests"] = self.wrapper.cache_misses
        merged["cache_hits_restored_accounting"] = True
        return merged


class CachedGeminiProvider:
    """Wraps GeminiVisionProvider with an on-disk response cache per request."""

    def __init__(
        self,
        real: GeminiVisionProvider,
        *,
        cache_root: Path,
        request_log_path: Path,
    ) -> None:
        self.real = real
        self.provider_name = real.provider_name
        self.model_id = real.model_id
        self.is_mock = False
        self.max_image_side = real.max_image_side
        self.max_image_bytes = real.max_image_bytes
        self.cache_root = cache_root
        self.request_log_path = request_log_path
        self.cache_hits = 0
        self.cache_misses = 0
        self.cached_delta: dict[str, Any] = {
            key: 0.0 for key in ACCOUNTING_NUMERIC_KEYS
        }
        self.cached_delta["errors"] = {}
        self.cached_delta["returned_models"] = {}
        self.accounting = _MergedAccounting(self)

    def model_info(self) -> dict[str, Any]:
        info = self.real.model_info()
        info["cache_root"] = str(self.cache_root.relative_to(ROOT))
        return info

    def _cache_key(
        self,
        images,
        prompt: str,
        response_model,
        mode: str,
        metadata: dict[str, Any] | None,
    ) -> tuple[str, str]:
        image_sig = ";".join(
            f"{img.label or ''}:{hashlib.sha256(img.data).hexdigest()[:16]}"
            for img in images
        )
        schema_json = json.dumps(
            response_model.model_json_schema(), sort_keys=True, ensure_ascii=False
        )
        payload = {
            "version": CACHE_VERSION,
            "provider": self.provider_name,
            "model_id": self.model_id,
            "mode": mode,
            "image_id": (metadata or {}).get("image_id"),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "schema_sha256": hashlib.sha256(schema_json.encode("utf-8")).hexdigest(),
            "response_model": response_model.__name__,
            "images_sha256": hashlib.sha256(image_sig.encode("utf-8")).hexdigest(),
        }
        key_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:20]
        return key_hash, json.dumps(payload, sort_keys=True, ensure_ascii=False)

    def _cache_path(self, mode: str, image_id: str, key_hash: str) -> Path:
        return (
            self.cache_root
            / safe_name(self.model_id)
            / mode.upper()
            / f"{safe_name(image_id)}__{key_hash}.json"
        )

    def _append_log(self, entry: dict[str, Any]) -> None:
        self.request_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.request_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def generate_structured(
        self,
        images,
        prompt: str,
        response_model,
        *,
        mode: str,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> ProviderCallResult:
        image_id = str((metadata or {}).get("image_id") or "unknown")
        key_hash, key_material = self._cache_key(
            images, prompt, response_model, mode, metadata
        )
        path = self._cache_path(mode, image_id, key_hash)
        if path.is_file():
            try:
                cached = load_json(path)
                meta = cached.get("cache_meta") or {}
                if (
                    meta.get("version") == CACHE_VERSION
                    and meta.get("key_hash") == key_hash
                    and meta.get("material") == key_material
                ):
                    parsed = None
                    if cached.get("ok") and cached.get("parsed") is not None:
                        parsed = response_model.model_validate(cached["parsed"])
                    warnings = list(cached.get("warnings") or [])
                    if "served_from_local_cache" not in warnings:
                        warnings.append("served_from_local_cache")
                    result = ProviderCallResult(
                        ok=bool(cached.get("ok")),
                        parsed=parsed,
                        provider=cached.get("provider", self.provider_name),
                        model_id=cached.get("model_id", self.model_id),
                        mode=cached.get("mode", mode),
                        latency_ms=float(cached.get("latency_ms") or 0.0),
                        attempts=int(cached.get("attempts") or 0),
                        error_kind=cached.get("error_kind"),
                        error=cached.get("error"),
                        valid_json=bool(cached.get("valid_json")),
                        valid_schema=bool(cached.get("valid_schema")),
                        model_returned=cached.get("model_returned"),
                        raw_text=cached.get("raw_text"),
                        usage=cached.get("usage"),
                        warnings=warnings,
                        is_mock=False,
                        images_count=int(cached.get("images_count") or 0),
                    )
                    add_delta(
                        self.cached_delta, cached.get("accounting_delta") or {}
                    )
                    self.cache_hits += 1
                    return result
            except Exception:
                # Corrupt/stale cache: ignore and make a real request (never print key).
                pass

        before = self.real.accounting.snapshot()
        result = self.real.generate_structured(
            images,
            prompt,
            response_model,
            mode=mode,
            metadata=metadata,
            **kwargs,
        )
        after = self.real.accounting.snapshot()
        delta = accounting_delta(before, after)
        self.cache_misses += 1
        cacheable = result.ok or result.error_kind not in TRANSIENT_NO_CACHE_ERRORS
        if cacheable:
            path.parent.mkdir(parents=True, exist_ok=True)
            record = result.to_dict(include_raw=True)
            record["cache_meta"] = {
                "version": CACHE_VERSION,
                "key_hash": key_hash,
                "material": key_material,
                "cached_utc": datetime.now(timezone.utc).isoformat(),
                "image_id": image_id,
                "mode": mode,
                "model_id": self.model_id,
                "response_model": response_model.__name__,
            }
            record["accounting_delta"] = delta
            write_json(path, record)
        self._append_log(
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "provider": self.provider_name,
                "model_id": self.model_id,
                "mode": mode,
                "image_id": image_id,
                "ok": result.ok,
                "error_kind": result.error_kind,
                "attempts": result.attempts,
                "latency_ms": result.latency_ms,
                "valid_json": result.valid_json,
                "valid_schema": result.valid_schema,
                "usage": result.usage,
                "cacheable": cacheable,
                "cache_file": str(path.relative_to(ROOT)) if cacheable else None,
            }
        )
        return result


def mode_complete(payload: dict[str, Any], target_ids: list[str]) -> bool:
    results = payload.get("results") or []
    by_id = {r.get("image_id"): r for r in results}
    for image_id in target_ids:
        rec = by_id.get(image_id)
        if rec is None:
            return False
        if rec.get("error_kind"):
            return False
        if rec.get("skipped"):
            continue
        if rec.get("mode") == "E":
            if not rec.get("verification"):
                return False
        else:
            if rec.get("analysis") is None:
                return False
    return True


def build_model_summary(
    run_dir: Path,
    annotations: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    model_id: str,
    stage: str,
) -> dict[str, Any]:
    summaries: dict[str, dict[str, Any]] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for mode in ("A", "B", "C", "D", "E"):
        path = run_dir / f"mode_{mode}.json"
        if not path.is_file():
            continue
        payload = load_json(path)
        payloads[mode] = payload
        if mode == "A":
            # Mode A is only saved in dev14 baseline; not overwritten by live runs.
            continue
        if stage == "primary3":
            continue
        summaries[mode] = summarize_run_payload(payload, annotations)
    out = {
        "model_id": model_id,
        "provider": "gemini",
        "stage": stage,
        "is_mock": False,
        "quality_claim": "live_small_dev_sample",
        "mode_summaries": summaries,
    }
    if stage == "dev14" and all(m in payloads for m in ("B", "C", "D")):
        out["cv_anchoring_analysis"] = analyze_cv_anchoring(
            annotations, rows, {m: payloads[m] for m in ("B", "C", "D")}
        )
    write_json(run_dir / "summary.json", out)
    return out


def run_live_stage(
    *,
    stage: str,
    models: list[str],
    modes: list[str],
    rate_limit_interval: float,
    verbose: bool,
    max_retries: int = 1,
) -> int:
    key = load_local_p07_key()
    model_probe = probe_models(key, LIVE_DIR / "model_probe.json")
    if not model_probe.get("ok"):
        print("MODEL PROBE FAILED; stopping", file=sys.stderr)
        return 10
    for model_id in models:
        if not (model_probe.get("selected_models") or {}).get(model_id, {}).get("available"):
            print(f"MODEL NOT AVAILABLE IN ACCOUNT: {model_id}", file=sys.stderr)
            return 11

    dev_annotations = load_dev_annotations()
    rows = load_rows()
    annotations = (
        subset_annotations(dev_annotations, PRIMARY3_IDS)
        if stage == "primary3"
        else dev_annotations
    )
    target_ids = sorted(annotations["images"])
    cache_root = LIVE_DIR / "cache"
    request_log = LIVE_DIR / "request_log.jsonl"
    all_model_summaries = {}

    for model_id in models:
        run_dir = LIVE_DIR / stage / safe_name(model_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"=== stage={stage} model={model_id} modes={','.join(modes)} images={len(target_ids)} ===",
            flush=True,
        )
        for mode in modes:
            out_path = run_dir / f"mode_{mode}.json"
            if mode == "A":
                print("[A] skipped here; baseline already saved", flush=True)
                continue
            if out_path.is_file():
                try:
                    existing = load_json(out_path)
                    if mode_complete(existing, target_ids):
                        print(f"[{mode}] already complete on disk; skip (0 requests)", flush=True)
                        continue
                except Exception:
                    pass
            try:
                real = create_provider(
                    "gemini",
                    model_id,
                    api_key_env="P07_GEMINI_API_KEY",
                    timeout_s=90.0,
                    max_retries=max_retries,
                    rate_limit_interval_s=rate_limit_interval,
                    retry_rate_limit=False,
                )
            except ProviderConfigurationError as exc:
                print(f"PROVIDER CONFIG ERROR: {exc}", file=sys.stderr)
                return 12
            cached_provider = CachedGeminiProvider(
                real, cache_root=cache_root, request_log_path=request_log
            )
            payload = run_mode_live(
                cached_provider,
                mode,
                annotations,
                rows,
                split="dev",
                max_crops=4,
                output_path=out_path,
                verbose=verbose,
                abort_on_rate_limit=True,
            )
            snap = cached_provider.accounting.snapshot()
            print(
                f"[{mode}] processed={len(payload.get('results') or [])} "
                f"api_attempts={snap.get('attempts')} success={snap.get('successful_calls')} "
                f"failed={snap.get('failed_calls')} cache_hits={snap.get('cache_hits')} "
                f"new_requests={snap.get('cache_misses_new_requests')} "
                f"tokens={snap.get('total_tokens')} aborted={payload.get('aborted_reason')}",
                flush=True,
            )
            if payload.get("aborted_reason"):
                print(
                    "STOP: rate/quota or provider error encountered; no further requests in this stage. "
                    f"reason={payload.get('aborted_reason')}",
                    file=sys.stderr,
                    flush=True,
                )
                build_model_summary(
                    run_dir, annotations, rows, model_id, stage
                )
                return 13
        summary = build_model_summary(run_dir, annotations, rows, model_id, stage)
        all_model_summaries[model_id] = summary
        write_json(
            LIVE_DIR / f"summary_{stage}.json",
            {
                "stage": stage,
                "models": all_model_summaries,
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "is_mock": False,
                "quality_claim": "live_small_dev_sample",
            },
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P0.7.1 live Gemini benchmark")
    parser.add_argument(
        "--stage", choices=["probe", "primary3", "dev14"], default="probe"
    )
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help=f"Comma-separated models (default {','.join(DEFAULT_MODELS)})",
    )
    parser.add_argument(
        "--modes",
        default="B,C",
        help="Comma-separated modes B,C,D,E (default B,C)",
    )
    parser.add_argument("--rate-limit-interval", type=float, default=8.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    modes = [m.strip().upper() for m in args.modes.split(",") if m.strip()]
    if not models or any(m not in DEFAULT_MODELS for m in models):
        print(
            f"Only verified free models allowed: {DEFAULT_MODELS}", file=sys.stderr
        )
        return 2
    if not modes or any(m not in {"B", "C", "D", "E"} for m in modes):
        print("Modes must be subset of B,C,D,E", file=sys.stderr)
        return 2
    try:
        if args.stage == "probe":
            key = load_local_p07_key()
            result = probe_models(key, LIVE_DIR / "model_probe.json")
            print(
                f"probe ok={result.get('ok')} models={result.get('total_models_returned')} "
                f"selected={json.dumps({k: v.get('available') for k, v in (result.get('selected_models') or {}).items()})}",
                flush=True,
            )
            return 0 if result.get("ok") else 10
        return run_live_stage(
            stage=args.stage,
            models=models,
            modes=modes,
            rate_limit_interval=args.rate_limit_interval,
            verbose=args.verbose,
            max_retries=args.max_retries,
        )
    except ProviderConfigurationError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 12
    except KeyboardInterrupt:
        print("Interrupted; completed requests are saved on disk and cached.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
