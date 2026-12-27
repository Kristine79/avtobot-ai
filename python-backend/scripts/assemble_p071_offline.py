"""Assemble partial Gemini 3.8 Flash results OFFLINE from saved cache only.

No API calls. Used after free-tier HTTP 429 stop: builds mode_B.json/mode_C.json
with all dev14 image slots (valid cached responses + explicit missing records)
and computes paired same-photo comparisons against Flash-Lite / primary3.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from multimodal_benchmark import (  # noqa: E402
    OUT_DIR,
    _predicted_items_from_analysis,
    _uncertainty_from_analysis,
    evaluate_prediction_records,
    load_dev_annotations,
    load_json,
    load_rows,
    score_image_predictions,
    summarize_run_payload,
    write_json,
)
from multimodal_guard import match_cv_and_llm  # noqa: E402
from scripts.run_p071_live import (  # noqa: E402
    ACCOUNTING_NUMERIC_KEYS,
    CACHE_VERSION,
    LIVE_DIR,
    add_delta,
    safe_name,
    subset_annotations,
    PRIMARY3_IDS,
)
from vision_llm_schemas import VisionAnalysis  # noqa: E402


def empty_accounting(model: str) -> dict[str, Any]:
    return {
        "provider": "gemini",
        "model_id": model,
        "attempts": 0,
        "successful_calls": 0,
        "failed_calls": 0,
        "failed_attempts": 0,
        "retries": 0,
        "rate_limit_waits": 0,
        "rate_limit_wait_seconds": 0.0,
        "backoff_waits": 0,
        "backoff_seconds": 0.0,
        "json_parsed_responses": 0,
        "invalid_json_responses": 0,
        "schema_valid_responses": 0,
        "schema_validation_failures": 0,
        "usage_reported_responses": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "images_sent": 0,
        "image_bytes_sent": 0,
        "total_call_latency_ms": 0.0,
        "avg_call_latency_ms": None,
        "errors": {},
        "returned_models": {},
    }


def assemble_mode(
    model: str,
    mode: str,
    annotations: dict[str, Any],
    rows: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cache_dir = LIVE_DIR / "cache" / safe_name(model) / mode
    cache_by_image: dict[str, dict[str, Any]] = {}
    for path in sorted(cache_dir.glob("*.json")):
        data = load_json(path)
        meta = data.get("cache_meta") or {}
        if data.get("ok") and data.get("parsed") is not None:
            cache_by_image[meta.get("image_id")] = data
    acc = empty_accounting(model)
    results: list[dict[str, Any]] = []
    for image_id in sorted(annotations["images"]):
        ann = annotations["images"][image_id]
        row = rows[image_id]
        cached = cache_by_image.get(image_id)
        if cached is None:
            results.append(
                {
                    "image_id": image_id,
                    "mode": mode,
                    "image_path": ann.get("image_path") or row.get("image_path"),
                    "api_calls": 0,
                    "api_requests": 0,
                    "latency_ms": None,
                    "error_kind": "not_run_or_failed_before_free_quota_stop",
                    "error": "no cached valid response (HTTP 429 quota stop or transient failure)",
                    "analysis": None,
                    "predicted_damage_present": None,
                    "predicted_damages": [],
                    "uncertainty": {},
                    "guard": None,
                    "skipped": False,
                    "missing_due_to_quota_stop": True,
                }
            )
            continue
        parsed = VisionAnalysis.model_validate(cached["parsed"])
        predicted = _predicted_items_from_analysis(parsed)
        call = {
            "ok": True,
            "provider": cached.get("provider"),
            "model_id": cached.get("model_id"),
            "model_returned": cached.get("model_returned"),
            "mode": mode,
            "latency_ms": cached.get("latency_ms"),
            "attempts": cached.get("attempts"),
            "error_kind": None,
            "error": None,
            "valid_json": cached.get("valid_json"),
            "valid_schema": cached.get("valid_schema"),
            "usage": cached.get("usage"),
            "warnings": list(cached.get("warnings") or [])
            + ["assembled_offline_from_saved_cache"],
            "is_mock": False,
            "images_count": cached.get("images_count"),
            "raw_text": cached.get("raw_text"),
        }
        records_call = dict(call)
        results.append(
            {
                "image_id": image_id,
                "mode": mode,
                "image_path": ann.get("image_path") or row.get("image_path"),
                "api_calls": 1,
                "api_requests": cached.get("attempts") or 1,
                "latency_ms": cached.get("latency_ms"),
                "error_kind": None,
                "error": None,
                "analysis": parsed.model_dump(),
                "predicted_damage_present": (
                    True
                    if parsed.damage_present == "yes"
                    else False
                    if parsed.damage_present == "no"
                    else None
                ),
                "predicted_damages": predicted,
                "scoring": score_image_predictions(ann, predicted),
                "uncertainty": _uncertainty_from_analysis(parsed),
                "guard": match_cv_and_llm(
                    row, parsed, mode=mode, provider="gemini", model_id=model
                ),
                "call": records_call,
                "skipped": False,
                "missing_due_to_quota_stop": False,
            }
        )
        add_delta(acc, cached.get("accounting_delta") or {})
    for key in ACCOUNTING_NUMERIC_KEYS:
        if key in {
            "rate_limit_wait_seconds",
            "backoff_seconds",
            "total_call_latency_ms",
        }:
            acc[key] = round(float(acc.get(key, 0.0)), 3)
        else:
            acc[key] = int(round(float(acc.get(key, 0.0))))
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        acc[key] = int(acc.get(key, 0)) if acc.get("usage_reported_responses", 0) else None
    calls = acc.get("successful_calls", 0) + acc.get("failed_calls", 0)
    acc["avg_call_latency_ms"] = (
        round(acc.get("total_call_latency_ms", 0.0) / calls, 2) if calls else None
    )
    valid_ids = sorted(cache_by_image)
    payload = {
        "run_meta": {
            "version": "p071.run.v1",
            "split": "dev",
            "mode": mode,
            "provider": "gemini",
            "model_id": model,
            "is_mock": False,
            "quality_claim": "live_partial_due_free_quota_429",
            "partial": True,
            "partial_reason": (
                "Free-tier HTTP 429 rate/quota limit encountered; requests stopped per task rule. "
                "This file was assembled offline from saved cache responses only (0 new API calls)."
            ),
            "valid_cached_images": valid_ids,
            "valid_cached_count": len(valid_ids),
            "total_split_images": len(annotations["images"]),
        },
        "accounting": acc,
        "results": results,
        "aborted_reason": "aborted_after_non_retryable_error:rate_limited",
    }
    return payload


def metrics_on_subset(
    annotations: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    image_ids: list[str],
    mode: str,
    model: str,
) -> dict[str, Any]:
    subset_ann = subset_annotations(annotations, image_ids)
    by_id = {r["image_id"]: r for r in records if r.get("analysis") is not None}
    selected = [by_id[i] for i in image_ids if i in by_id]
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    attempts = 0
    for r in selected:
        usage = (r.get("call") or {}).get("usage") or {}
        for k in tokens:
            if isinstance(usage.get(k), int):
                tokens[k] += usage[k]
        attempts += int((r.get("call") or {}).get("attempts") or 0)
    return evaluate_prediction_records(
        subset_ann,
        selected,
        mode=mode,
        provider="gemini",
        model_id=model,
        is_mock=False,
        latency_values=[
            float(r["latency_ms"]) for r in selected if r.get("latency_ms") is not None
        ],
        api_requests=attempts,
        api_calls=len(selected),
        tokens=tokens,
        valid_json_rate=1.0 if selected else None,
        valid_schema_rate=1.0 if selected else None,
        accounting=None,
        split="dev_subset:" + ",".join(image_ids),
    )


def main() -> int:
    annotations = load_dev_annotations()
    rows = load_rows()
    flash = "gemini-3.8-flash"
    lite = "gemini-3.5-flash-lite"
    out_dir = LIVE_DIR / "dev14" / safe_name(flash)
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode in ("B", "C"):
        payload = assemble_mode(flash, mode, annotations, rows)
        write_json(out_dir / f"mode_{mode}.json", payload)
        summary = summarize_run_payload(payload, annotations)
        m = summary["metrics"]
        print(
            f"Flash {mode} partial: valid={m['images_valid_for_metrics']}/{m['images_total']} "
            f"attempts={m['validity']['api_requests']} tokens={(m['tokens'] or {}).get('total_tokens')}"
        )

    # Paired same-photo comparisons (offline)
    lite_B = load_json(LIVE_DIR / "dev14" / safe_name(lite) / "mode_B.json")["results"]
    lite_C = load_json(LIVE_DIR / "dev14" / safe_name(lite) / "mode_C.json")["results"]
    flash_B = load_json(out_dir / "mode_B.json")["results"]
    flash_C = load_json(out_dir / "mode_C.json")["results"]
    primary_dir_flash = LIVE_DIR / "primary3" / safe_name(flash)
    primary_dir_lite = LIVE_DIR / "primary3" / safe_name(lite)
    # Use primary3 files (all 3 images complete for both models/modes)
    primary_metrics = {}
    for model, base in ((flash, primary_dir_flash), (lite, primary_dir_lite)):
        for mode in ("B", "C"):
            payload = load_json(base / f"mode_{mode}.json")
            summary = summarize_run_payload(
                payload, subset_annotations(annotations, PRIMARY3_IDS)
            )
            primary_metrics[f"{model}:{mode}"] = summary["metrics"]
    flash_B_valid_ids = sorted(
        r["image_id"]
        for r in flash_B
        if r.get("analysis") is not None
    )
    paired = {
        "primary3_metrics": primary_metrics,
        "dev14_B_paired_valid_flash_images": {
            "image_ids": flash_B_valid_ids,
            "flash": metrics_on_subset(
                annotations,
                flash_B,
                image_ids=flash_B_valid_ids,
                mode="B",
                model=flash,
            ),
            "flash_lite": metrics_on_subset(
                annotations,
                lite_B,
                image_ids=flash_B_valid_ids,
                mode="B",
                model=lite,
            ),
        },
    }
    # Flash C has only 3 primary3 images cached; compare on those exactly
    flash_C_ids = sorted(r["image_id"] for r in flash_C if r.get("analysis") is not None)
    paired["dev14_C_paired_valid_flash_images"] = {
        "image_ids": flash_C_ids,
        "flash": metrics_on_subset(
            annotations, flash_C, image_ids=flash_C_ids, mode="C", model=flash
        ),
        "flash_lite": metrics_on_subset(
            annotations, lite_C, image_ids=flash_C_ids, mode="C", model=lite
        ),
    }
    write_json(LIVE_DIR / "paired_and_partial.json", paired)
    print("Wrote paired_and_partial.json and partial Flash mode_B/mode_C.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
