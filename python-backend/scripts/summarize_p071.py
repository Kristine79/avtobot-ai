"""Summarize real P0.7.1 live Gemini results and compare models/modes.

Reads only saved files under eval_results_multimodal/p071_live/ and baseline
Mode A. Never calls external APIs. Writes comparison.json / comparison.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from multimodal_benchmark import (  # noqa: E402
    analyze_cv_anchoring,
    load_dev_annotations,
    load_json,
    load_rows,
    score_image_predictions,
    summarize_run_payload,
    write_json,
    _predicted_items_from_analysis,
    _predicted_items_from_row,
)
from multimodal_guard import extract_llm_damages  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results_multimodal"
LIVE = OUT / "p071_live"
BASELINE = OUT / "baseline" / "dev_cv_pipeline" / "summary.json"
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
MODEL_LABELS = {
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
}
MODES = ["A", "B", "C", "D", "E"]


def safe_name(v: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9._-]+", "_", v).strip("_")[:120]


def load_mode_payload(model: str, mode: str, stage: str = "dev14") -> dict | None:
    path = LIVE / stage / safe_name(model) / f"mode_{mode}.json"
    if not path.is_file():
        return None
    return load_json(path)


def slim_metrics(m: dict[str, Any] | None) -> dict[str, Any] | None:
    if not m:
        return None
    return {
        "mode": m.get("mode"),
        "provider": m.get("provider"),
        "model_id": m.get("model_id"),
        "images_total": m.get("images_total"),
        "images_valid_for_metrics": m.get("images_valid_for_metrics"),
        "images_binary_scored": m.get("images_binary_scored"),
        "images_uncertain_presence_abstained": m.get(
            "images_uncertain_presence_abstained"
        ),
        "image_level": m.get("image_level"),
        "damage_level": m.get("damage_level"),
        "uncertainty_handling": m.get("uncertainty_handling"),
        "validity": m.get("validity"),
        "latency": m.get("latency"),
        "tokens": m.get("tokens"),
        "accounting": {
            k: (m.get("accounting") or {}).get(k)
            for k in (
                "attempts",
                "successful_calls",
                "failed_calls",
                "retries",
                "rate_limit_waits",
                "backoff_waits",
                "json_parsed_responses",
                "invalid_json_responses",
                "schema_valid_responses",
                "schema_validation_failures",
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "total_call_latency_ms",
                "cache_hits",
                "cache_misses_new_requests",
                "errors",
            )
        }
        if m.get("accounting")
        else None,
        "candidate_verification": m.get("candidate_verification"),
        "images_skipped_no_ambiguous_candidates": m.get(
            "images_skipped_no_ambiguous_candidates"
        ),
        "images_processed": m.get("images_processed"),
        "images_with_api_call": m.get("images_with_api_call"),
        "api_requests": m.get("api_requests"),
        "api_calls": m.get("api_calls"),
        "valid_json_rate": m.get("valid_json_rate"),
        "valid_schema_rate": m.get("valid_schema_rate"),
        "errors": m.get("errors"),
    }


def find_examples(
    annotations: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    model: str,
    mode: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    images = annotations["images"]
    result = {
        "llm_corrected_cv_presence_fp": [],
        "llm_new_presence_fp": [],
        "llm_missed_damage_presence": [],
        "llm_found_cv_missed_presence": [],
        "llm_corrected_cv_damage_miss": [],
        "llm_lost_cv_full_match": [],
        "llm_extra_unmatched_examples": [],
        "llm_predictions_on_clean_examples": [],
    }
    for rec in payload.get("results") or []:
        image_id = rec.get("image_id")
        if rec.get("error_kind") or rec.get("skipped"):
            continue
        if rec.get("analysis") is None or rec.get("predicted_damage_present") is None:
            continue
        ann = images[image_id]
        row = rows[image_id]
        cv_pred = _predicted_items_from_row(row)
        llm_pred = _predicted_items_from_analysis(rec["analysis"])
        cv_present = len(cv_pred) > 0
        llm_present = bool(rec["predicted_damage_present"])
        gt_present = bool(ann["damage_present"])
        cv_score = score_image_predictions(ann, cv_pred)
        llm_score = rec.get("scoring") or score_image_predictions(ann, llm_pred)
        base = {
            "image_id": image_id,
            "gt_damage_present": gt_present,
            "cv_damage_present": cv_present,
            "cv_damages": [
                {
                    "type": p.get("damage_type"),
                    "part": p.get("part_name"),
                    "status": p.get("mapping_status"),
                }
                for p in cv_pred
            ],
            "llm_damage_present": llm_present,
            "llm_uncertainty": rec.get("uncertainty"),
            "llm_damages": [
                {
                    "type": p.get("damage_type"),
                    "part": p.get("part_name"),
                    "severity": p.get("visible_severity"),
                    "certainty": p.get("certainty"),
                    "artifact": p.get("artifact_likelihood"),
                }
                for p in llm_pred
            ],
            "cv_scoring": {
                "gt_full": cv_score.get("gt_full_match"),
                "gt_total": cv_score.get("gt_total"),
                "unmatched": len(cv_score.get("unmatched_predictions") or []),
            },
            "llm_scoring": {
                "gt_full": llm_score.get("gt_full_match"),
                "gt_total": llm_score.get("gt_total"),
                "unmatched": len(llm_score.get("unmatched_predictions") or []),
            },
        }
        if not gt_present and cv_present and not llm_present:
            result["llm_corrected_cv_presence_fp"].append(base)
        if not gt_present and not cv_present and llm_present:
            result["llm_new_presence_fp"].append(base)
        if gt_present and cv_present and not llm_present:
            result["llm_missed_damage_presence"].append(base)
        if gt_present and not cv_present and llm_present:
            result["llm_found_cv_missed_presence"].append(base)
        if not gt_present and llm_present:
            result["llm_predictions_on_clean_examples"].append(base)
        for unmatched in llm_score.get("unmatched_predictions") or []:
            result["llm_extra_unmatched_examples"].append(
                {
                    "image_id": image_id,
                    "gt_damage_present": gt_present,
                    "prediction": {
                        "type": unmatched.get("damage_type"),
                        "part": unmatched.get("part_name"),
                        "certainty": unmatched.get("certainty"),
                        "artifact": unmatched.get("artifact_likelihood"),
                    },
                }
            )
        # Damage-level GT corrections/losses
        cv_gt = cv_score.get("gt_damages") or []
        llm_gt = llm_score.get("gt_damages") or []
        for c, l in zip(cv_gt, llm_gt):
            item = {
                "image_id": image_id,
                "gt_id": l.get("gt_id"),
                "description": l.get("description"),
                "acceptable_types": l.get("acceptable_damage_types"),
                "expected_parts": l.get("expected_part_groups"),
                "cv_full": c.get("full_match"),
                "llm_full": l.get("full_match"),
                "llm_type_match": l.get("type_match"),
                "llm_part_match": l.get("part_match"),
                "llm_damages": base["llm_damages"],
                "cv_damages": base["cv_damages"],
            }
            if not c.get("full_match") and l.get("full_match"):
                result["llm_corrected_cv_damage_miss"].append(item)
            if c.get("full_match") and not l.get("full_match"):
                result["llm_lost_cv_full_match"].append(item)
    return result


def special_cases(
    annotations: dict[str, Any], payload: dict[str, Any]
) -> dict[str, Any]:
    by_id = {r["image_id"]: r for r in payload.get("results") or []}
    out: dict[str, Any] = {
        "fender_related": [],
        "reflection_related": [],
        "broken_light_or_glass": [],
        "multiple_damages": [],
        "uncertain_images": [],
    }
    for image_id, ann in annotations["images"].items():
        rec = by_id.get(image_id)
        if not rec or rec.get("analysis") is None:
            continue
        analysis = rec["analysis"]
        damages = analysis.get("damages") or []
        parts_text = " ".join(
            [d.get("part_name", "") for d in damages]
            + [p.get("part_name", "") for p in analysis.get("visible_parts") or []]
        ).lower()
        summary = {
            "image_id": image_id,
            "damage_present": analysis.get("damage_present"),
            "uncertainty_level": analysis.get("uncertainty_level"),
            "photo_sufficient": analysis.get("photo_sufficient"),
            "additional_views_recommended": analysis.get("additional_views_recommended"),
            "visible_parts": [p.get("part_name") for p in analysis.get("visible_parts") or []],
            "damages": [
                {
                    "type": d.get("damage_type"),
                    "part": d.get("part_name"),
                    "severity": d.get("visible_severity"),
                    "certainty": d.get("certainty"),
                    "artifact": d.get("artifact_likelihood"),
                }
                for d in damages
            ],
            "artifacts": [
                {"kind": a.get("kind"), "location": a.get("location")}
                for a in analysis.get("artifacts") or []
            ],
        }
        tags = set(ann.get("difficulty_tags") or [])
        if "fender" in parts_text or "wing" in parts_text or "крыл" in parts_text or "fender_absent_from_cv_classes" in tags:
            out["fender_related"].append(summary)
        if "strong_reflections" in tags or analysis.get("artifacts"):
            out["reflection_related"].append(summary)
        gt_types = {
            t
            for d in ann.get("damages") or []
            for t in d.get("acceptable_damage_types") or []
        }
        if gt_types & {"lamp_broken", "glass_shatter"}:
            out["broken_light_or_glass"].append(summary)
        if len(ann.get("damages") or []) >= 2:
            out["multiple_damages"].append(summary)
        if (
            analysis.get("damage_present") == "uncertain"
            or analysis.get("photo_sufficient") is False
            or analysis.get("uncertainty_level") in {"high", "medium"}
            or analysis.get("additional_views_recommended")
        ):
            out["uncertain_images"].append(summary)
    return out


def main() -> int:
    dev = load_dev_annotations()
    rows = load_rows()
    baseline = load_json(BASELINE) if BASELINE.is_file() else {}
    baseline_metrics = (baseline.get("mode_summaries") or {}).get("A", {}).get("metrics")
    probe = load_json(LIVE / "model_probe.json") if (LIVE / "model_probe.json").is_file() else {}
    comparison: dict[str, Any] = {
        "version": "p071.comparison.v1",
        "generated_on": "2026-12-26",
        "models": {},
        "primary3": {},
        "mode_a_baseline_dev14": slim_metrics(baseline_metrics),
        "model_probe": {
            "ok": probe.get("ok"),
            "selected_models": probe.get("selected_models"),
            "total_models_returned": probe.get("total_models_returned"),
        },
        "quality_notes": [
            "Manual dev14 GT is small and not exhaustive; no localization metrics for VLM.",
            "Agreement between models is not proof of correctness; scores/certainty are not calibrated.",
            "Uncertain image-level answers are excluded from binary image-level metrics.",
            "Gemini free-tier HTTP 429 stopped requests; Flash dev14 is partial (B 6/14, C 3/14 cached); D/E not run.",
            "Flash partial metrics are computed over valid cached images only; use paired comparisons on identical photos.",
        ],
    }

    for model in MODELS:
        model_data: dict[str, Any] = {
            "label": MODEL_LABELS[model],
            "dev14": {},
            "examples": {},
            "special_cases": {},
            "anchoring": {},
        }
        payloads: dict[str, dict] = {}
        summaries: dict[str, dict] = {}
        for mode in ("B", "C", "D", "E"):
            payload = load_mode_payload(model, mode)
            if payload is None:
                continue
            payloads[mode] = payload
            summary = summarize_run_payload(payload, dev)
            summaries[mode] = summary
            entry = slim_metrics(summary["metrics"]) or {}
            run_meta = payload.get("run_meta") or {}
            if run_meta.get("partial"):
                entry["partial"] = True
                entry["partial_reason"] = run_meta.get("partial_reason")
                entry["valid_cached_images"] = run_meta.get("valid_cached_images")
            model_data["dev14"][mode] = entry
            if mode in {"B", "C", "D"}:
                model_data["special_cases"][mode] = special_cases(dev, payload)
            if mode in {"B", "C", "D"}:
                model_data["examples"][mode] = find_examples(
                    dev, rows, model, mode, payload
                )
            else:
                model_data["examples"]["E"] = {
                    "note": (
                        "Mode E only verifies ambiguous candidates; see "
                        "candidate_verification in dev14.E metrics."
                    )
                }
        if "B" in payloads and "C" in payloads:
            model_data["anchoring"] = analyze_cv_anchoring(
                dev,
                rows,
                {m: payloads[m] for m in ("B", "C", "D") if m in payloads},
            )
        # primary3
        primary: dict[str, Any] = {}
        for mode in ("B", "C"):
            payload = load_mode_payload(model, mode, stage="primary3")
            if payload is None:
                continue
            rows_out = []
            for rec in payload.get("results") or []:
                an = rec.get("analysis") or {}
                rows_out.append(
                    {
                        "image_id": rec.get("image_id"),
                        "error_kind": rec.get("error_kind"),
                        "damage_present": an.get("damage_present"),
                        "damages": an.get("damages"),
                        "visible_parts": [
                            p.get("part_name") for p in an.get("visible_parts") or []
                        ],
                        "image_quality": an.get("image_quality"),
                        "photo_sufficient": an.get("photo_sufficient"),
                        "additional_views_recommended": an.get(
                            "additional_views_recommended"
                        ),
                        "uncertainty_level": an.get("uncertainty_level"),
                        "uncertainty_reasons": an.get("uncertainty_reasons"),
                        "artifacts": an.get("artifacts"),
                        "usage": (rec.get("call") or {}).get("usage"),
                        "latency_ms": rec.get("latency_ms"),
                        "valid_schema": (rec.get("call") or {}).get("valid_schema"),
                    }
                )
            primary[mode] = rows_out
        model_data["primary3"] = primary
        comparison["models"][model] = model_data

    write_json(LIVE / "comparison.json", comparison)

    # Markdown summary
    lines: list[str] = ["# P0.7.1 live comparison (generated)", ""]
    if baseline_metrics:
        il = baseline_metrics["image_level"]
        dl = baseline_metrics["damage_level"]
        lat = baseline_metrics["latency"]
        lines.append("## Mode A — CV only (dev14, real baseline)")
        lines.append(
            f"- P/R/F1/FPR: {il['precision']}/{il['recall']}/{il['f1']}/{il['false_positive_rate']}; "
            f"TP/FP/TN/FN={il['TP']}/{il['FP']}/{il['TN']}/{il['FN']}"
        )
        lines.append(
            f"- GT full match {dl['gt_full_match']}/{dl['gt_damages_total']}; "
            f"part-any {dl['gt_part_match']}/{dl['gt_damages_total']}; "
            f"type-any {dl['gt_type_match']}/{dl['gt_damages_total']}; "
            f"missed full {dl['gt_missed_full']}; unmatched/extra {dl['unmatched_or_extra_predictions']}"
        )
        lines.append(
            f"- Latency avg/median/p95 ms: {lat['avg_ms']}/{lat['median_ms']}/{lat['p95_ms']}; API requests 0"
        )
    for model in MODELS:
        md = comparison["models"].get(model) or {}
        lines.append("")
        lines.append(f"## {MODEL_LABELS[model]}")
        if not md.get("dev14"):
            lines.append("- Нет сохранённых dev14 результатов.")
            continue
        lines.append(
            "| Mode | valid/total | P | R | F1 | FPR | full GT | type-any | part-any | missed | extra | valid JSON | valid schema | avg ms | requests | tokens |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mode in ("B", "C", "D"):
            m = md["dev14"].get(mode)
            if not m:
                continue
            il = m.get("image_level") or {}
            dl = m.get("damage_level") or {}
            va = m.get("validity") or {}
            lat = m.get("latency") or {}
            tok = m.get("tokens") or {}
            mode_label = mode + (" (partial)" if m.get("partial") else "")
            lines.append(
                f"| {mode_label} | {m.get('images_valid_for_metrics')}/{m.get('images_total')} | "
                f"{il.get('precision')} | {il.get('recall')} | {il.get('f1')} | {il.get('false_positive_rate')} | "
                f"{dl.get('gt_full_match')}/{dl.get('gt_damages_total')} | "
                f"{dl.get('gt_type_match')}/{dl.get('gt_damages_total')} | "
                f"{dl.get('gt_part_match')}/{dl.get('gt_damages_total')} | "
                f"{dl.get('gt_missed_full')} | {dl.get('unmatched_or_extra_predictions')} | "
                f"{va.get('valid_json_rate')} | {va.get('valid_schema_rate')} | "
                f"{lat.get('avg_ms')} | {va.get('api_requests')} | {tok.get('total_tokens')} |"
            )
        if "E" in md["dev14"]:
            e = md["dev14"]["E"]
            cv = e.get("candidate_verification") or {}
            lines.append(
                f"- E: processed={e.get('images_processed')}, skipped={e.get('images_skipped_no_ambiguous_candidates')}, "
                f"api_requests={e.get('api_requests')}, candidates={cv.get('candidates_total')}, "
                f"verdicts={cv.get('verdict_counts')}, supported_on_unsupported={cv.get('supported_on_gt_unsupported')}, "
                f"supported_rate_on_unsupported={cv.get('supported_rate_on_gt_unsupported_cv')}"
            )
        anch = md.get("anchoring") or {}
        if anch.get("modes"):
            for amode in ("B", "C", "D"):
                s = anch["modes"].get(amode)
                if not s:
                    continue
                lines.append(
                    f"- Anchoring {amode}: agreement_supported={s.get('agreement_rate_with_supported_cv')} "
                    f"agreement_unsupported={s.get('agreement_rate_with_unsupported_cv')} "
                    f"llm_positive_rate={s.get('llm_positive_rate')} "
                    f"delta_vs_B={s.get('delta_vs_B')}"
                )
    (LIVE / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote eval_results_multimodal/p071_live/comparison.json and comparison.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
