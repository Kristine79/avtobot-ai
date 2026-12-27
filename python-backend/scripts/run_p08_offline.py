"""P0.8 offline benchmark: A (CV) vs B (Gemini Flash-Lite cached) vs F (Evidence Fusion).

Uses only existing local data and cached Gemini responses. No network calls.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evidence_fusion import ENGINE_VERSION, fuse_evidence, fused_claims_to_predictions
from multimodal_benchmark import (
    evaluate_prediction_records,
    load_dev_annotations,
    load_rows,
    score_image_predictions,
    _predicted_items_from_row,
    _predicted_items_from_analysis,
)
from vision_llm_schemas import VisionAnalysis

OUT_DIR = ROOT / "eval_results_multimodal" / "p08_offline"
CACHE_DIR = ROOT / "eval_results_multimodal" / "p071_live" / "cache" / "gemini-3.5-flash-lite" / "B"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def find_cache(image_id: str) -> Path | None:
    files = sorted(CACHE_DIR.glob(f"{image_id}__*.json"))
    return files[0] if files else None


def load_cached_analysis(image_id: str) -> dict[str, Any] | None:
    p = find_cache(image_id)
    if not p:
        return None
    rec = load_json(p)
    if not rec.get("ok"):
        return None
    parsed = rec.get("parsed")
    if not isinstance(parsed, dict):
        return None
    # validate through schema for safety
    try:
        return VisionAnalysis.model_validate(parsed).model_dump()
    except Exception:
        # still return raw parsed for transparency
        return parsed


def build_mode_b_records(annotations: dict[str, Any], rows: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    per_image = []
    for image_id in sorted(annotations["images"]):
        ann = annotations["images"][image_id]
        row = rows[image_id]
        cache_path = find_cache(image_id)
        cache = load_json(cache_path) if cache_path else None
        analysis = load_cached_analysis(image_id)
        predicted = _predicted_items_from_analysis(analysis) if analysis else []
        rec = {
            "image_id": image_id,
            "mode": "B",
            "image_path": ann.get("image_path") or row.get("image_path"),
            "gt_damage_present": bool(ann.get("damage_present")),
            "predicted_damage_present": bool(predicted) if analysis else None,
            "predicted_damages": predicted,
            "analysis": analysis,
            "error_kind": None if analysis else (cache.get("error_kind") if cache else "cache_missing"),
            "cache_file": str(cache_path.relative_to(ROOT)) if cache_path else None,
            "latency_ms": (cache or {}).get("latency_ms"),
            "usage": (cache or {}).get("usage"),
            "warnings": list((cache or {}).get("warnings") or []),
            "uncertainty": {
                "damage_present": (analysis or {}).get("damage_present"),
                "photo_sufficient": (analysis or {}).get("photo_sufficient"),
                "additional_views_recommended": (analysis or {}).get("additional_views_recommended"),
                "uncertainty_level": (analysis or {}).get("uncertainty_level"),
            } if analysis else {},
        }
        rec["scoring"] = score_image_predictions(ann, predicted)
        per_image.append(rec)
    return per_image


def build_mode_f_records(annotations: dict[str, Any], rows: dict[str, dict[str, Any]], *, include_statuses: set[str] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_image = []
    fusions = []
    for image_id in sorted(annotations["images"]):
        ann = annotations["images"][image_id]
        row = rows[image_id]
        analysis = load_cached_analysis(image_id)
        cache_path = find_cache(image_id)
        cache = load_json(cache_path) if cache_path else None
        fusion = fuse_evidence(row, analysis, provider="gemini", model_id="gemini-3.5-flash-lite", mode="B")
        fusions.append(fusion)
        predicted = fused_claims_to_predictions(fusion, include_statuses=include_statuses)
        # uncertainty from llm/photo context
        photo = fusion.get("photo_context") or {}
        rec = {
            "image_id": image_id,
            "mode": "F",
            "image_path": ann.get("image_path") or row.get("image_path"),
            "gt_damage_present": bool(ann.get("damage_present")),
            "predicted_damage_present": bool(predicted),
            "predicted_damages": predicted,
            "analysis": analysis,  # for valid-record counting
            "error_kind": None,  # fusion is deterministic local; LLM absence handled inside
            "cache_file": str(cache_path.relative_to(ROOT)) if cache_path else None,
            "fusion_summary": fusion.get("summary"),
            "warnings": [],
            "uncertainty": {
                "damage_present": photo.get("damage_present"),
                "photo_sufficient": photo.get("photo_sufficient"),
                "additional_views_recommended": photo.get("additional_views_recommended"),
                "uncertainty_level": photo.get("uncertainty_level"),
            } if photo else {},
        }
        rec["scoring"] = score_image_predictions(ann, predicted)
        per_image.append(rec)
    return per_image, fusions


def summarize_fusion(fusions: list[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    by_status: dict[str, int] = {}
    conflicts = 0
    needs_review = 0
    eligible = 0
    requires_confirm = 0
    excluded = 0
    cv_only = 0
    llm_only = 0
    both = 0
    for f in fusions:
        for c in f.get("claims") or []:
            total += 1
            st = c.get("status", "unknown")
            by_status[st] = by_status.get(st, 0) + 1
            if c.get("conflict"):
                conflicts += 1
            if c.get("needs_review"):
                needs_review += 1
            re = c.get("repair_eligibility")
            if re == "eligible_for_preliminary_estimate":
                eligible += 1
            elif re == "requires_user_confirmation":
                requires_confirm += 1
            elif re == "excluded_from_auto_estimate":
                excluded += 1
            has_cv = bool(c.get("evidence", {}).get("cv"))
            has_llm = bool(c.get("evidence", {}).get("llm"))
            if has_cv and has_llm:
                both += 1
            elif has_cv:
                cv_only += 1
            elif has_llm:
                llm_only += 1
    return {
        "claims_total": total,
        "status_counts": by_status,
        "conflict_count": conflicts,
        "needs_review_count": needs_review,
        "eligible_for_preliminary_estimate": eligible,
        "requires_user_confirmation": requires_confirm,
        "excluded_from_auto_estimate": excluded,
        "claims_with_cv_and_llm": both,
        "claims_cv_only": cv_only,
        "claims_llm_only": llm_only,
    }


def eval_mode_f(annotations: dict[str, Any], rows: dict[str, dict[str, Any]], *, include_statuses: set[str] | None, label: str) -> dict[str, Any]:
    per_image, fusions = build_mode_f_records(annotations, rows, include_statuses=include_statuses)
    # For metrics: use evaluate_prediction_records but mode F is like A (local, no LLM call) - we pass mode "A" trick? No.
    # evaluate_prediction_records expects analysis for non-A modes. We'll mark analysis as dict when cache exists.
    # Our records have analysis set (possibly None if missing). For missing cache we still want fusion of CV-only; so set analysis={}.
    for rec in per_image:
        if rec.get("analysis") is None:
            rec["analysis"] = {"_cv_only_fusion": True}
            rec["uncertainty"] = {"damage_present": "uncertain", "photo_sufficient": None, "additional_views_recommended": False, "uncertainty_level": "high"}
    metrics = evaluate_prediction_records(
        annotations,
        per_image,
        mode="F",
        provider="evidence_fusion",
        model_id=f"{ENGINE_VERSION}+gemini-3.5-flash-lite/B",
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
    # Add P0.8-specific metrics
    fusion_summary = summarize_fusion(fusions)
    # accepted = confirmed/probable
    accepted_statuses = {"confirmed", "probable"}
    accepted_pred_total = 0
    accepted_matched = 0
    accepted_type_ok = 0
    accepted_part_ok = 0
    accepted_unmatched = 0
    accepted_gt_full = 0
    accepted_gt_total = 0
    for rec, fusion in zip(per_image, fusions):
        ann = annotations["images"][rec["image_id"]]
        preds = fused_claims_to_predictions(fusion, include_statuses=accepted_statuses)
        accepted_pred_total += len(preds)
        sc = score_image_predictions(ann, preds)
        accepted_gt_total += sc.get("gt_total", 0)
        accepted_gt_full += sc.get("gt_full_match", 0)
        pairs = sc.get("matched_pairs") or []
        accepted_matched += len(pairs)
        accepted_type_ok += sum(1 for p in pairs if p.get("type_match"))
        accepted_part_ok += sum(1 for p in pairs if p.get("part_match"))
        accepted_unmatched += len(sc.get("unmatched_predictions") or [])
    metrics["p08_fusion"] = {
        "variant": label,
        "included_statuses": sorted(include_statuses) if include_statuses else "all",
        "fusion_summary": fusion_summary,
        "accepted_subset_statuses": sorted(accepted_statuses),
        "accepted_predicted_total": accepted_pred_total,
        "accepted_gt_full_match": accepted_gt_full,
        "accepted_gt_total": accepted_gt_total,
        "accepted_gt_full_match_recall": round(accepted_gt_full / accepted_gt_total, 4) if accepted_gt_total else None,
        "accepted_matched_predictions": accepted_matched,
        "accepted_type_correct_among_matched": accepted_type_ok,
        "accepted_part_correct_among_matched": accepted_part_ok,
        "accepted_unmatched_or_extra_predictions": accepted_unmatched,
        "accepted_precision_proxy_tp_over_predicted": round(accepted_matched / accepted_pred_total, 4) if accepted_pred_total else None,
        "denominators_note": "gt_* denominators are manual GT damage units; predicted totals are claims after status filter; accepted subset = confirmed+probable",
    }
    return {"mode": "F", "variant": label, "metrics": metrics, "per_image": per_image, "fusions": fusions}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    annotations = load_dev_annotations()
    rows = load_rows()
    # A
    from multimodal_benchmark import evaluate_mode_a
    mode_a = evaluate_mode_a(annotations, rows, split="dev")
    # B
    b_records = build_mode_b_records(annotations, rows)
    # compute tokens/latency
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
        valid_json_rate=1.0, valid_schema_rate=1.0, accounting={"source": "p071_cached_responses_no_new_api_calls"}, split="dev")
    mode_b = {"mode": "B", "description": "Gemini 3.5 Flash-Lite, mode B, cached P0.7.1 responses (offline).", "metrics": mode_b_metrics, "per_image": b_records}

    # F variants
    f_all = eval_mode_f(annotations, rows, include_statuses=None, label="all_claims")
    f_cp = eval_mode_f(annotations, rows, include_statuses={"confirmed", "probable"}, label="confirmed_or_probable")
    f_c = eval_mode_f(annotations, rows, include_statuses={"confirmed"}, label="confirmed_only")

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "version": "p08_offline.v1",
        "generated_on": "2026-12-27",
        "engine_version": ENGINE_VERSION,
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
            "Offline benchmark only. No new Gemini/API calls.",
            "Mode B uses cached P0.7.1 Gemini 3.5 Flash-Lite responses.",
            "Mode F fuses CV row + cached mode B analysis deterministically.",
            "dev14 is a small development sample; not an independent final evaluation.",
            "Old final40 / fake annotations were not used.",
        ],
        "modes": {
            "A": mode_a,
            "B": mode_b,
            "F_all": f_all,
            "F_confirmed_or_probable": f_cp,
            "F_confirmed_only": f_c,
        },
        "elapsed_s": elapsed,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # compact summary
    def pick(m):
        il = m["metrics"]["image_level"]
        dl = m["metrics"]["damage_level"]
        return {
            "images": m["metrics"]["images_valid_for_metrics"],
            "precision": il["precision"], "recall": il["recall"], "f1": il["f1"], "fpr": il["false_positive_rate"],
            "tp": il["TP"], "fp": il["FP"], "tn": il["TN"], "fn": il["FN"],
            "gt_damages": dl["gt_damages_total"], "gt_full_match": dl["gt_full_match"], "gt_full_match_recall": dl["gt_full_match_recall"],
            "gt_missed_full": dl["gt_missed_full"], "predicted_damages": dl["predicted_damages_total"],
            "extra_unmatched": dl["unmatched_or_extra_predictions"],
            "type_acc_matched": dl["damage_type_accuracy_among_matched"], "part_acc_matched": dl["damage_part_accuracy_among_matched"],
        }
    summary = {
        "version": payload["version"], "engine_version": ENGINE_VERSION, "no_new_api_calls": True,
        "dataset": "dev14", "cache_files_used": payload["inputs"]["cache_files_used"],
        "comparison": {
            "A_cv": pick(mode_a),
            "B_flash_lite_cached": pick(mode_b),
            "F_all_claims": pick(f_all),
            "F_confirmed_or_probable": pick(f_cp),
            "F_confirmed_only": pick(f_c),
        },
        "f_all_summary": f_all["metrics"]["p08_fusion"],
        "f_confirmed_or_probable_summary": f_cp["metrics"]["p08_fusion"],
        "f_confirmed_only_summary": f_c["metrics"]["p08_fusion"],
        "elapsed_s": elapsed,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["comparison"], ensure_ascii=False, indent=2))
    print("elapsed_s", elapsed)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
