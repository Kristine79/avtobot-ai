"""P0.9 offline benchmark: A (CV) vs B (cached Gemini) vs F (P0.8 fusion) vs G (Gemini-first).

Uses only local CV output (eval_results_parts_mapping) and cached Gemini
Flash-Lite mode B responses. No network calls, no new AI requests, 0 RUB.
Old P0.8 results are preserved untouched; P0.9 writes to its own directory.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evidence_fusion import ENGINE_VERSION
from gemini_first_fusion import (
    BUCKET_ADDITIONAL,
    BUCKET_CONFLICTS,
    BUCKET_PRIMARY,
    ENGINE_VERSION_G,
    fuse_evidence_gemini_first,
    g_claims_to_predictions,
)
from multimodal_benchmark import (
    evaluate_mode_a,
    evaluate_prediction_records,
    load_dev_annotations,
    load_rows,
    score_image_predictions,
)
from run_p08_offline import (
    build_mode_b_records,
    eval_mode_f,
    find_cache,
    load_cached_analysis,
)

OUT_DIR = ROOT / "eval_results_multimodal" / "p09"
P08_DIR = ROOT / "eval_results_multimodal" / "p08_offline"


def build_mode_g_records(
    annotations: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    *,
    include_buckets: set[str] | None,
    include_statuses: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build per-image benchmark records for strategy G (deterministic, offline)."""
    per_image = []
    fusions = []
    for image_id in sorted(annotations["images"]):
        ann = annotations["images"][image_id]
        row = rows[image_id]
        analysis = load_cached_analysis(image_id)
        cache_path = find_cache(image_id)
        fusion = fuse_evidence_gemini_first(
            row, analysis, provider="gemini", model_id="gemini-3.5-flash-lite", mode="B"
        )
        fusions.append(fusion)
        predicted = g_claims_to_predictions(
            fusion, include_buckets=include_buckets, include_statuses=include_statuses
        )
        photo = fusion.get("photo_context") or {}
        rec = {
            "image_id": image_id,
            "mode": "G",
            "image_path": ann.get("image_path") or row.get("image_path"),
            "gt_damage_present": bool(ann.get("damage_present")),
            "predicted_damage_present": bool(predicted),
            "predicted_damages": predicted,
            "analysis": analysis,
            "error_kind": None,
            "cache_file": str(cache_path.relative_to(ROOT)) if cache_path else None,
            "fusion_summary": fusion.get("summary"),
            "warnings": [],
            "uncertainty": {
                "damage_present": photo.get("damage_present"),
                "photo_sufficient": photo.get("photo_sufficient"),
                "additional_views_recommended": photo.get("additional_views_recommended"),
                "uncertainty_level": photo.get("uncertainty_level"),
            }
            if photo
            else {},
        }
        rec["scoring"] = score_image_predictions(ann, predicted)
        per_image.append(rec)
    return per_image, fusions


def summarize_g(fusions: list[dict[str, Any]]) -> dict[str, Any]:
    """P0.9-specific descriptive summary for strategy G."""
    out = {
        "claims_total": 0,
        "bucket_counts": {BUCKET_PRIMARY: 0, BUCKET_ADDITIONAL: 0, BUCKET_CONFLICTS: 0, "rejected_candidates": 0},
        "status_counts": {},
        "conflict_count": 0,
        "needs_review_count": 0,
        "user_confirmations_required": 0,
        "eligible_for_preliminary_estimate": 0,
        "requires_user_confirmation": 0,
        "excluded_from_auto_estimate": 0,
        "cv_evidence_preserved": 0,
        "cv_evidence_removed": 0,
        "llm_evidence_total": 0,
        "rejected_detail": [],
    }
    for f in fusions:
        s = f.get("summary") or {}
        out["claims_total"] += s.get("claims_total", 0)
        for b, v in (s.get("bucket_counts") or {}).items():
            out["bucket_counts"][b] = out["bucket_counts"].get(b, 0) + v
        for st, v in (s.get("status_counts") or {}).items():
            out["status_counts"][st] = out["status_counts"].get(st, 0) + v
        out["conflict_count"] += s.get("conflict_count", 0)
        out["needs_review_count"] += s.get("needs_review_count", 0)
        out["user_confirmations_required"] += s.get("user_confirmations_required", 0)
        out["eligible_for_preliminary_estimate"] += s.get("eligible_for_preliminary_estimate", 0)
        out["requires_user_confirmation"] += s.get("requires_user_confirmation", 0)
        out["excluded_from_auto_estimate"] += s.get("excluded_from_auto_estimate", 0)
        out["cv_evidence_preserved"] += s.get("cv_evidence_preserved", 0)
        out["cv_evidence_removed"] += s.get("cv_evidence_removed", 0)
        out["llm_evidence_total"] += s.get("llm_evidence_count", 0)
        for c in f.get("rejected_candidates") or []:
            out["rejected_detail"].append(
                {
                    "image_id": c.get("image_id"),
                    "claim_id": c.get("claim_id"),
                    "reasons": c.get("status_reasons"),
                }
            )
    return out


def eval_mode_g(
    annotations: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    *,
    include_buckets: set[str] | None,
    include_statuses: set[str] | None,
    label: str,
) -> dict[str, Any]:
    per_image, fusions = build_mode_g_records(
        annotations, rows, include_buckets=include_buckets, include_statuses=include_statuses
    )
    # Same valid-record handling as F: fusion is local/deterministic; when the
    # LLM cache is missing the image still scores CV-only but abstains on
    # presence (no LLM evidence -> uncertain presence).
    for rec in per_image:
        if rec.get("analysis") is None:
            rec["analysis"] = {"_cv_only_fusion": True}
            rec["uncertainty"] = {
                "damage_present": "uncertain",
                "photo_sufficient": None,
                "additional_views_recommended": False,
                "uncertainty_level": "high",
            }
    metrics = evaluate_prediction_records(
        annotations,
        per_image,
        mode="G",
        provider="gemini_first_fusion",
        model_id=f"{ENGINE_VERSION_G}+gemini-3.5-flash-lite/B",
        is_mock=False,
        latency_values=[],
        api_requests=0,
        api_calls=0,
        tokens=None,
        valid_json_rate=None,
        valid_schema_rate=None,
        accounting={"note": "offline_local_fusion_no_network_calls"},
        split="dev",
    )
    metrics["p09_fusion"] = {
        "variant": label,
        "included_buckets": sorted(include_buckets) if include_buckets else "default(primary+conflicts)",
        "included_statuses": sorted(include_statuses) if include_statuses else "all",
        "fusion_summary": summarize_g(fusions),
    }
    return {"mode": "G", "variant": label, "metrics": metrics, "per_image": per_image, "fusions": fusions}


def pick(m: dict[str, Any]) -> dict[str, Any]:
    """Compact comparison row with explicit selective vs end-to-end metrics."""
    met = m["metrics"]
    cov = met["coverage"]
    sel = met["image_level_selective"]
    e2e = met["image_level_end_to_end"]
    dl = met["damage_level"]
    return {
        "total_images": cov["total_images"],
        "valid_images": cov["valid_images"],
        "binary_scored": cov["binary_scored"],
        "abstained": cov["abstained"],
        "abstained_damaged": cov["abstained_damaged"],
        "abstained_clean": cov["abstained_clean"],
        "coverage": cov["coverage"],
        "selective": {
            "TP": sel["TP"], "FP": sel["FP"], "TN": sel["TN"], "FN": sel["FN"],
            "precision": sel["selective_precision"],
            "recall": sel["selective_recall"],
            "f1": sel["selective_f1"],
            "fpr": sel["selective_false_positive_rate"],
        },
        "end_to_end": {
            "TP": e2e["TP"], "FP": e2e["FP"], "TN": e2e["TN"], "FN": e2e["FN"],
            "precision": e2e["precision"],
            "damage_detection_recall": e2e["damage_detection_recall"],
            "f1": e2e["f1"],
            "fpr": e2e["false_positive_rate"],
            "denominator_damaged": e2e["denominator_damaged_images"],
            "denominator_clean": e2e["denominator_clean_images"],
        },
        "damage_level": {
            "gt_damages": dl["gt_damages_total"],
            "gt_full_match": dl["gt_full_match"],
            "gt_full_match_recall": dl["gt_full_match_recall"],
            "missed_damages": dl["gt_missed_full"],
            "predicted_damages": dl["predicted_damages_total"],
            "extra_unmatched": dl["unmatched_or_extra_predictions"],
            "type_acc_matched": dl["damage_type_accuracy_among_matched"],
            "part_acc_matched": dl["damage_part_accuracy_among_matched"],
        },
    }


def build_examples(
    annotations: dict[str, Any],
    modes: dict[str, Any],
) -> dict[str, Any]:
    """Example selection by explicit criteria (never filename hand-tuning)."""
    g_main = modes["G_main"]
    f_all = modes["F_all"]
    examples: dict[str, Any] = {
        "selection_criteria": {
            "success": "G primary finding with status confirmed/probable that fully matches a manual GT damage unit (type+part)",
            "error_conflict": "G conflict bucket claims (type/part/spatial contradiction kept for review)",
            "abstention": "images where the LLM abstained on presence (damage_present=uncertain)",
            "false_positive": "claims predicted on a manually clean image",
        },
        "success": [],
        "error_conflict": [],
        "abstention": [],
        "false_positive": [],
    }
    for rec, fusion in zip(g_main["per_image"], g_main["fusions"]):
        image_id = rec["image_id"]
        ann = annotations["images"][image_id]
        scoring = rec.get("scoring") or {}
        for pair in scoring.get("matched_pairs") or []:
            if not pair.get("full_match"):
                continue
            idx = pair.get("prediction_index")
            pred = (rec.get("predicted_damages") or [])[idx] if idx is not None else None
            if pred and pred.get("status") in {"confirmed", "probable"}:
                examples["success"].append(
                    {
                        "image_id": image_id,
                        "claim_id": pred.get("claim_id"),
                        "status": pred.get("status"),
                        "predicted_type": pair.get("predicted_type"),
                        "predicted_part": pair.get("predicted_part"),
                        "gt_id": pair.get("gt_id"),
                    }
                )
        for c in fusion.get("conflicts") or []:
            examples["error_conflict"].append(
                {
                    "image_id": image_id,
                    "claim_id": c.get("claim_id"),
                    "type": c.get("canonical_type"),
                    "part_group": c.get("part_group"),
                    "reasons": c.get("status_reasons"),
                }
            )
        if (fusion.get("photo_context") or {}).get("damage_present") == "uncertain":
            examples["abstention"].append(
                {
                    "image_id": image_id,
                    "gt_damage_present": bool(ann.get("damage_present")),
                    "llm_damage_present": "uncertain",
                    "g_additional_candidates": len(fusion.get("additional_candidates") or []),
                    "note": "abstention_is_not_a_detection_success_end_to_end_fn_if_damaged",
                }
            )
        if not ann.get("damage_present"):
            for pred in rec.get("predicted_damages") or []:
                examples["false_positive"].append(
                    {
                        "image_id": image_id,
                        "claim_id": pred.get("claim_id"),
                        "bucket": pred.get("bucket"),
                        "status": pred.get("status"),
                        "type": pred.get("canonical_type"),
                        "part_group": pred.get("part_name"),
                    }
                )
    # cross-check: F behaviour untouched by P0.9 (claims total preserved)
    examples["f_invariance_probe"] = {
        "f_all_claims_total": f_all["metrics"]["p08_fusion"]["fusion_summary"]["claims_total"],
        "note": "must equal the P0.8 stored value (38) — strategy F behavior unchanged",
    }
    return examples


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not P08_DIR.joinpath("results.json").is_file():
        raise SystemExit("p08_offline/results.json missing; refusing to overwrite history")
    annotations = load_dev_annotations()
    rows = load_rows()

    mode_a = evaluate_mode_a(annotations, rows, split="dev")

    b_records = build_mode_b_records(annotations, rows)
    latencies = [r["latency_ms"] for r in b_records if isinstance(r.get("latency_ms"), (int, float))]
    tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for r in b_records:
        u = r.get("usage") or {}
        for k in tokens:
            if isinstance(u.get(k), (int, float)):
                tokens[k] += int(u[k])
    mode_b_metrics = evaluate_prediction_records(
        annotations, b_records, mode="B", provider="gemini", model_id="gemini-3.5-flash-lite",
        is_mock=False, latency_values=latencies, api_requests=14, api_calls=14, tokens=tokens,
        valid_json_rate=1.0, valid_schema_rate=1.0,
        accounting={"source": "p071_cached_responses_no_new_api_calls"}, split="dev")
    mode_b = {"mode": "B", "description": "Gemini 3.5 Flash-Lite, mode B, cached P0.7.1 responses (offline).", "metrics": mode_b_metrics, "per_image": b_records}

    f_all = eval_mode_f(annotations, rows, include_statuses=None, label="all_claims")
    f_cp = eval_mode_f(annotations, rows, include_statuses={"confirmed", "probable"}, label="confirmed_or_probable")

    g_main = eval_mode_g(annotations, rows, include_buckets=None, include_statuses=None, label="main_primary_plus_conflicts")
    g_cp = eval_mode_g(annotations, rows, include_buckets=None, include_statuses={"confirmed", "probable"}, label="main_confirmed_or_probable")
    g_all = eval_mode_g(
        annotations, rows,
        include_buckets={BUCKET_PRIMARY, BUCKET_ADDITIONAL, BUCKET_CONFLICTS},
        include_statuses=None,
        label="all_including_additional_candidates",
    )

    modes = {
        "A": mode_a,
        "B": mode_b,
        "F_all": f_all,
        "F_confirmed_or_probable": f_cp,
        "G_main": g_main,
        "G_main_confirmed_or_probable": g_cp,
        "G_all_including_candidates": g_all,
    }
    examples = build_examples(annotations, modes)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "version": "p09_offline.v1",
        "generated_on": "2026-12-27",
        "engine_version_f": ENGINE_VERSION,
        "engine_version_g": ENGINE_VERSION_G,
        "no_new_api_calls": True,
        "budget_rub": 0,
        "dataset": "dev14",
        "inputs": {
            "annotations": "eval_results_multimodal/annotations/dev_annotations.json",
            "cv_rows": "eval_results_parts_mapping/results.json",
            "llm_cache": "eval_results_multimodal/p071_live/cache/gemini-3.5-flash-lite/B",
            "cache_files_used": sum(1 for r in b_records if r.get("cache_file")),
        },
        "notes": [
            "Offline benchmark only. No new Gemini/API calls. 0 RUB.",
            "Mode B uses cached P0.7.1 Gemini 3.5 Flash-Lite responses (independent mode B: no CV context was sent).",
            "Strategy F (p08.evidence_fusion.v1) is unchanged; G (p09.gemini_first_fusion.v1) is a separate module.",
            "End-to-end metrics use identical denominators for all modes; abstention counts as no damage reported.",
            "dev14 is a small development sample; not an independent final evaluation.",
            "final40 / fake annotations were not used.",
        ],
        "modes": modes,
        "examples": examples,
        "elapsed_s": elapsed,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = {
        "version": payload["version"],
        "engine_version_f": ENGINE_VERSION,
        "engine_version_g": ENGINE_VERSION_G,
        "no_new_api_calls": True,
        "dataset": "dev14",
        "cache_files_used": payload["inputs"]["cache_files_used"],
        "abstention_policy": payload["modes"]["A"]["metrics"]["image_level_end_to_end"]["abstention_policy"],
        "comparison": {name: pick(m) for name, m in modes.items()},
        "f_all_fusion_summary": f_all["metrics"]["p08_fusion"]["fusion_summary"],
        "g_fusion_summary": g_main["metrics"]["p09_fusion"]["fusion_summary"],
        "elapsed_s": elapsed,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["comparison"], ensure_ascii=False, indent=2))
    print("elapsed_s", elapsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
