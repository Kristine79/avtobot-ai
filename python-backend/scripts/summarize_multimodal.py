"""Build compact P0.7 machine/readable summaries from saved artifacts.

Never presents offline mock self-test as Vision LLM quality results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from multimodal_benchmark import (  # noqa: E402
    OUT_DIR,
    FINAL_MANIFEST_PATH,
    FINAL_TEMPLATE_PATH,
    load_dev_annotations,
    load_json,
    load_rows,
    write_json,
)
from multimodal_guard import select_ambiguous_candidates  # noqa: E402

BASELINE_SUMMARY = OUT_DIR / "baseline" / "dev_cv_pipeline" / "summary.json"
BASELINE_MODE_A = OUT_DIR / "baseline" / "dev_cv_pipeline" / "mode_A.json"
SELF_TEST_SUMMARY = (
    OUT_DIR / "self_test" / "dev_mock_mock-offline-v1" / "summary.json"
)
PROVIDER_RESEARCH = OUT_DIR / "provider_research.json"


def _slim_metrics(metrics: dict) -> dict:
    keep = {
        "mode": metrics.get("mode"),
        "split": metrics.get("split"),
        "provider": metrics.get("provider"),
        "model_id": metrics.get("model_id"),
        "is_mock": metrics.get("is_mock"),
        "quality_claim": metrics.get("quality_claim"),
        "images_total": metrics.get("images_total"),
        "images_valid_for_metrics": metrics.get("images_valid_for_metrics"),
        "images_failed_or_invalid": metrics.get("images_failed_or_invalid"),
        "images_binary_scored": metrics.get("images_binary_scored"),
        "images_uncertain_presence_abstained": metrics.get(
            "images_uncertain_presence_abstained"
        ),
        "image_level": metrics.get("image_level"),
        "damage_level": metrics.get("damage_level"),
        "uncertainty_handling": metrics.get("uncertainty_handling"),
        "validity": metrics.get("validity"),
        "latency": metrics.get("latency"),
        "tokens": metrics.get("tokens"),
        "accounting": metrics.get("accounting"),
        "localization_metrics": metrics.get("localization_metrics"),
        "candidate_verification": metrics.get("candidate_verification"),
        "images_skipped_no_ambiguous_candidates": metrics.get(
            "images_skipped_no_ambiguous_candidates"
        ),
        "images_processed": metrics.get("images_processed"),
        "images_with_api_call": metrics.get("images_with_api_call"),
        "api_requests": metrics.get("api_requests"),
        "api_calls": metrics.get("api_calls"),
        "valid_json_rate": metrics.get("valid_json_rate"),
        "valid_schema_rate": metrics.get("valid_schema_rate"),
        "mock_warning": metrics.get("mock_warning"),
    }
    return {k: v for k, v in keep.items() if v is not None}


def _fmt(value, digits=3):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    dev = load_dev_annotations()
    rows = load_rows()
    provider_research = load_json(PROVIDER_RESEARCH) if PROVIDER_RESEARCH.is_file() else {}
    baseline_summary = load_json(BASELINE_SUMMARY) if BASELINE_SUMMARY.is_file() else None
    baseline_mode_a = load_json(BASELINE_MODE_A) if BASELINE_MODE_A.is_file() else None
    self_test_summary = load_json(SELF_TEST_SUMMARY) if SELF_TEST_SUMMARY.is_file() else None
    final_manifest = load_json(FINAL_MANIFEST_PATH) if FINAL_MANIFEST_PATH.is_file() else {}
    final_template = load_json(FINAL_TEMPLATE_PATH) if FINAL_TEMPLATE_PATH.is_file() else {}

    tricky = []
    images_with_candidates = 0
    for image_id in sorted(dev["images"]):
        cands = select_ambiguous_candidates(rows[image_id])
        if cands:
            images_with_candidates += 1
        tricky.append({"image_id": image_id, "ambiguous_candidates": len(cands)})

    dev_meta = dev["_meta"]
    mode_a = (baseline_summary or {}).get("mode_summaries", {}).get("A", {}).get("metrics")
    per_image_a = []
    if baseline_mode_a:
        for rec in baseline_mode_a.get("results") or []:
            sc = rec.get("scoring") or {}
            per_image_a.append(
                {
                    "image_id": rec["image_id"],
                    "gt_damage_present": rec["gt_damage_present"],
                    "cv_predicted_present": rec["predicted_damage_present"],
                    "cv_damages_count": len(rec.get("predicted_damages") or []),
                    "gt_damages_count": rec["gt_damages_count"],
                    "gt_full_match": sc.get("gt_full_match"),
                    "gt_type_match": sc.get("gt_type_match"),
                    "gt_part_match": sc.get("gt_part_match"),
                    "gt_missed_full": sc.get("gt_missed_full"),
                    "unmatched_or_extra_predictions": len(sc.get("unmatched_predictions") or []),
                    "mapping_status_counts": rec.get("mapping_status_counts"),
                    "predicted_damages": [
                        {
                            "index": p.get("damage_index"),
                            "type": p.get("damage_type"),
                            "part": p.get("part_name"),
                            "status": p.get("mapping_status"),
                            "conf_uncalibrated": p.get("confidence_uncalibrated"),
                        }
                        for p in rec.get("predicted_damages") or []
                    ],
                }
            )

    live_runs = []
    runs_dir = OUT_DIR / "runs"
    if runs_dir.is_dir():
        for path in sorted(runs_dir.glob("*/*/summary.json")):
            try:
                live_runs.append(
                    {
                        "path": str(path.relative_to(OUT_DIR)),
                        "provider": load_json(path).get("provider"),
                        "model_id": load_json(path).get("model_id"),
                        "split": load_json(path).get("split"),
                        "mode_summaries": {
                            m: _slim_metrics(item.get("metrics") or {})
                            for m, item in (
                                load_json(path).get("mode_summaries") or {}
                            ).items()
                        },
                    }
                )
            except Exception:
                continue

    summary = {
        "version": "p07.summary.v1",
        "generated_on": "2026-12-26",
        "live_vlm_status": (
            "NOT_RUN: no fresh free API key supplied; legacy env keys were not used. "
            "Only mode A (real CV baseline) and offline mock plumbing self-test were executed."
            if not live_runs
            else f"LIVE_RUNS_PRESENT:{len(live_runs)}"
        ),
        "budget": "0 RUB / no paid services / no paid fallback",
        "production_changed": False,
        "default_detector_changed": False,
        "repair_cost_implemented": False,
        "dev_dataset": {
            "images": dev_meta["count_images"],
            "damages": dev_meta["count_damages"],
            "clean_images": dev_meta["clean_images"],
            "ambiguous_trigger_images": images_with_candidates,
            "ambiguous_trigger_candidates_total": sum(x["ambiguous_candidates"] for x in tricky),
            "per_image_ambiguous_trigger": tricky,
        },
        "final_holdout": {
            "status": (final_manifest.get("_meta") or {}).get("status"),
            "images": (final_manifest.get("_meta") or {}).get("count_images"),
            "template_status": (final_template.get("_meta") or {}).get("status"),
            "metrics_computed": False,
            "reason": "manual annotation pending; CLI blocks final split metrics",
        },
        "mode_a_dev_real_cv_baseline": {
            "metrics": _slim_metrics(mode_a) if mode_a else None,
            "per_image": per_image_a,
        },
        "live_runs": live_runs,
        "offline_mock_self_test": (
            {
                "warning": (
                    "NOT Vision LLM quality results. Offline deterministic mock copies CV in C/D "
                    "and returns uncertain in B to test plumbing and anchoring detection."
                ),
                "quality_claim": "none_offline_self_test_only",
                "mode_summaries": {
                    mode: _slim_metrics(item["metrics"])
                    for mode, item in (
                        (self_test_summary or {}).get("mode_summaries") or {}
                    ).items()
                },
            }
            if self_test_summary
            else None
        ),
        "provider_research": {
            "retrieved_on": provider_research.get("retrieved_on"),
            "live_inference_status": provider_research.get("live_inference_status"),
            "providers": [
                {
                    "provider": p.get("provider"),
                    "free_inference_confirmed": p.get("free_inference_confirmed"),
                    "status_for_p07": p.get("status_for_p07"),
                    "models_verified_free": p.get("models_verified_free"),
                }
                for p in provider_research.get("providers") or []
            ],
            "openrouter_free_vision_models_snapshot": [
                {
                    "id": m.get("id"),
                    "context_length": m.get("context_length"),
                    "input_modalities": m.get("input_modalities"),
                    "structured_outputs_supported": "structured_outputs"
                    in (m.get("supported_parameters") or []),
                    "response_format_supported": "response_format"
                    in (m.get("supported_parameters") or []),
                }
                for m in (
                    (provider_research.get("openrouter_models_snapshot") or {}).get(
                        "free_vision_text_models"
                    )
                    or []
                )
            ],
        },
    }
    write_json(OUT_DIR / "summary.json", summary)

    lines: list[str] = []
    lines.append("# P0.7 multimodal benchmark — machine summary\n")
    if live_runs:
        lines.append(
            f"**Live Vision LLM runs present: {len(live_runs)}** — see `live_runs` in "
            "summary.json and per-run summary.json files. Offline mock results are "
            "plumbing self-test only and NOT model quality.\n"
        )
    else:
        lines.append(
            "**Live Vision LLM run: NOT RUN** — no fresh free key was provided; existing legacy "
            "env keys were not used. Mode A below is real CV output; offline mock results are "
            "plumbing self-test only and NOT model quality.\n"
        )
    lines.append("## Provider research snapshot (2026-12-26)\n")
    lines.append("| Provider | Free confirmed | P0.7 status |\n|---|---|---|")
    for p in provider_research.get("providers") or []:
        lines.append(
            f"| {p.get('provider')} | {p.get('free_inference_confirmed')} | {p.get('status_for_p07')} |"
        )
    lines.append("\n### OpenRouter free image-input text-output models (public API snapshot)\n")
    lines.append("| Model ID | Context | Inputs | structured_outputs | response_format |\n|---|---:|---|---|---|")
    for m in summary["provider_research"]["openrouter_free_vision_models_snapshot"]:
        lines.append(
            f"| `{m['id']}` | {m['context_length']} | {','.join(m['input_modalities'] or [])} | "
            f"{m['structured_outputs_supported']} | {m['response_format_supported']} |"
        )

    if mode_a:
        il = mode_a.get("image_level") or {}
        dl = mode_a.get("damage_level") or {}
        lines.append("\n## Mode A — real CV pipeline baseline on dev14\n")
        lines.append(
            f"- Images: {mode_a['images_valid_for_metrics']}/{mode_a['images_total']}; "
            f"TP/FP/TN/FN = {il.get('TP')}/{il.get('FP')}/{il.get('TN')}/{il.get('FN')}"
        )
        lines.append(
            f"- Image-level P/R/F1/FPR = {_fmt(il.get('precision'))} / {_fmt(il.get('recall'))} / "
            f"{_fmt(il.get('f1'))} / {_fmt(il.get('false_positive_rate'))}"
        )
        lines.append(
            f"- GT damages: {dl.get('gt_damages_total')}; full(type+part) match "
            f"{dl.get('gt_full_match')}/{dl.get('gt_damages_total')} "
            f"({_fmt(dl.get('gt_full_match_recall'))}); type-any match {dl.get('gt_type_match')}; "
            f"part-any match {dl.get('gt_part_match')}; missed full {dl.get('gt_missed_full')}"
        )
        lines.append(
            f"- Predictions: {dl.get('predicted_damages_total')} total, "
            f"{dl.get('matched_predictions')} matched, "
            f"{dl.get('unmatched_or_extra_predictions')} unmatched/extra, "
            f"{dl.get('predictions_on_clean_images')} on clean images"
        )
        lat = mode_a.get("latency") or {}
        lines.append(
            f"- Latency avg/median/p95 ms: {lat.get('avg_ms')} / {lat.get('median_ms')} / "
            f"{lat.get('p95_ms')}; API requests: 0; tokens: n/a"
        )
        lines.append("\n### Per-image Mode A\n")
        lines.append("| Image | GT | CV pred | CV n | GT n | full | type | part | extra | statuses |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
        for r in per_image_a:
            lines.append(
                f"| {r['image_id']} | {r['gt_damage_present']} | {r['cv_predicted_present']} | "
                f"{r['cv_damages_count']} | {r['gt_damages_count']} | {r['gt_full_match']} | "
                f"{r['gt_type_match']} | {r['gt_part_match']} | "
                f"{r['unmatched_or_extra_predictions']} | {r['mapping_status_counts']} |"
            )
    if live_runs:
        lines.append("\n## Live runs present\n")
        for lr in live_runs:
            lines.append(
                f"- {lr['provider']} / {lr['model_id']} / {lr['split']} "
                f"({lr['path']}): modes={list((lr.get('mode_summaries') or {}).keys())}"
            )
    lines.append("\n## Offline mock plumbing self-test (NOT quality)\n")
    if self_test_summary:
        for mode, item in (self_test_summary.get("mode_summaries") or {}).items():
            m = item["metrics"]
            if mode == "E":
                lines.append(
                    f"- E: processed={m.get('images_processed')}, skipped="
                    f"{m.get('images_skipped_no_ambiguous_candidates')}, "
                    f"api_requests={m.get('api_requests')}, candidates="
                    f"{(m.get('candidate_verification') or {}).get('candidates_total')}"
                )
            else:
                il = m.get("image_level") or {}
                lines.append(
                    f"- {mode}: valid={m.get('images_valid_for_metrics')}/{m.get('images_total')}, "
                    f"TP/FP/TN/FN={il.get('TP')}/{il.get('FP')}/{il.get('TN')}/{il.get('FN')}, "
                    f"P/R/F1={_fmt(il.get('precision'))}/{_fmt(il.get('recall'))}/{_fmt(il.get('f1'))}, "
                    f"is_mock={m.get('is_mock')}"
                )
        lines.append(
            "\nMock rule: B returns uncertain; C/D copy CV; E returns uncertain verdicts. "
            "This validates adapter/prompts/metrics/anchoring plumbing and MUST NOT be cited as model quality."
        )
    lines.append("\n## Final holdout\n")
    lines.append(
        f"- 40 reserved images (disjoint from dev14); status="
        f"{(final_manifest.get('_meta') or {}).get('status')}; "
        "metrics not computed until manual annotation is completed."
    )
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote eval_results_multimodal/summary.json and summary.md")


if __name__ == "__main__":
    main()
