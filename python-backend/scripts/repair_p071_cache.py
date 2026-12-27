"""Offline revalidation of saved P0.7.1 Gemini responses (no API calls).

If a cached response failed only due to a client-side schema normalization
fix, re-validate raw_text locally and update the cache record/accounting.
Never calls the API and never prints secrets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from multimodal_benchmark import write_json  # noqa: E402
from vision_llm_schemas import VerificationResult, VisionAnalysis  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = ROOT / "eval_results_multimodal" / "p071_live" / "cache"


def main() -> int:
    repaired = 0
    checked = 0
    still_bad = 0
    for path in sorted(CACHE_ROOT.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        checked += 1
        if data.get("ok"):
            # Clean up double-counted call-level error from earlier offline repair.
            delta = data.get("accounting_delta") or {}
            errors = dict(delta.get("errors") or {})
            if (
                data.get("valid_schema")
                and delta.get("schema_validation_failures", 0) == 0
                and errors.get("schema_validation_error", 0) > 0
            ):
                errors.pop("schema_validation_error", None)
                delta["errors"] = errors
                data["accounting_delta"] = delta
                write_json(path, data)
                repaired += 1
            continue
        if data.get("error_kind") != "schema_validation_error":
            continue
        model_name = (data.get("cache_meta") or {}).get("response_model")
        model_cls = (
            VerificationResult
            if model_name == "VerificationResult"
            else VisionAnalysis
            if model_name == "VisionAnalysis"
            else None
        )
        raw = data.get("raw_text")
        if model_cls is None or not raw:
            still_bad += 1
            continue
        try:
            parsed = model_cls.model_validate_json(raw)
        except Exception as exc:
            print(f"STILL_INVALID {path.name}: {type(exc).__name__}: {str(exc)[:200]}")
            still_bad += 1
            continue
        data["ok"] = True
        data["parsed"] = parsed.model_dump()
        data["valid_schema"] = True
        data["valid_json"] = True
        data["error_kind"] = None
        data["error"] = None
        warnings = list(data.get("warnings") or [])
        if "revalidated_offline_after_version_normalization" not in warnings:
            warnings.append("revalidated_offline_after_version_normalization")
        data["warnings"] = warnings
        delta = data.get("accounting_delta") or {}
        delta["successful_calls"] = int(delta.get("successful_calls", 0)) + 1
        delta["failed_calls"] = max(0, int(delta.get("failed_calls", 0)) - 1)
        delta["failed_attempts"] = max(0, int(delta.get("failed_attempts", 0)) - 1)
        delta["schema_valid_responses"] = int(delta.get("schema_valid_responses", 0)) + 1
        delta["schema_validation_failures"] = max(
            0, int(delta.get("schema_validation_failures", 0)) - 1
        )
        errors = dict(delta.get("errors") or {})
        if errors.get("schema_validation_error"):
            # Provider counts schema failure once at attempt level and once at
            # final call level; both must be removed when offline revalidation succeeds.
            errors["schema_validation_error"] -= 2
            if errors["schema_validation_error"] <= 0:
                errors.pop("schema_validation_error", None)
        delta["errors"] = errors
        data["accounting_delta"] = delta
        write_json(path, data)
        repaired += 1
    print(f"checked={checked} repaired={repaired} still_bad={still_bad}")
    return 0 if still_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
