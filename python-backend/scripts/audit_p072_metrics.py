"""P0.7.2 audit of benchmark metric definitions/denominators (no API calls).

Reads only manual dev annotations and saved summary metrics (not model
predictions per image). Verifies arithmetic identities and documents metric
ambiguities/proposed future fixes without retroactively changing old scores.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results_multimodal" / "p072" / "metrics_audit.json"
DEV = ROOT / "eval_results_multimodal" / "annotations" / "dev_annotations.json"
BASELINE = ROOT / "eval_results_multimodal" / "baseline" / "dev_cv_pipeline" / "summary.json"
LITE = (
    ROOT
    / "eval_results_multimodal"
    / "p071_live"
    / "dev14"
    / "gemini-3.5-flash-lite"
    / "summary.json"
)


def close(a, b, tol=1e-4):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def ratio(num, den):
    return round(num / den, 4) if den else None


def check_mode(name: str, m: dict) -> dict:
    il = m.get("image_level") or {}
    dl = m.get("damage_level") or {}
    checks = {}
    tp, fp, tn, fn = il.get("TP", 0), il.get("FP", 0), il.get("TN", 0), il.get("FN", 0)
    checks["binary_sum_equals_images_binary_scored"] = (
        tp + fp + tn + fn == m.get("images_binary_scored")
    )
    checks["precision_matches"] = close(il.get("precision"), ratio(tp, tp + fp))
    checks["recall_matches"] = close(il.get("recall"), ratio(tp, tp + fn))
    prec, rec = il.get("precision"), il.get("recall")
    expected_f1 = (
        round(2 * prec * rec / (prec + rec), 4)
        if prec is not None and rec is not None and (prec + rec) > 0
        else None
    )
    checks["f1_matches"] = close(il.get("f1"), expected_f1)
    checks["fpr_matches"] = close(
        il.get("false_positive_rate"), ratio(fp, fp + tn)
    )
    checks["valid_le_total"] = (
        (m.get("images_valid_for_metrics") or 0) <= (m.get("images_total") or 0)
    )
    checks["full_match_le_gt_total"] = (
        (dl.get("gt_full_match") or 0) <= (dl.get("gt_damages_total") or 0)
    )
    checks["missed_equals_gt_minus_full"] = (
        (dl.get("gt_missed_full") or 0)
        == (dl.get("gt_damages_total") or 0) - (dl.get("gt_full_match") or 0)
    )
    checks["clean_predictions_le_extra"] = (
        (dl.get("predictions_on_clean_images") or 0)
        <= (dl.get("unmatched_or_extra_predictions") or 0)
    )
    checks["unmatched_le_predicted_total"] = (
        (dl.get("unmatched_or_extra_predictions") or 0)
        <= (dl.get("predicted_damages_total") or 0)
    )
    return {
        "mode": name,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "values": {
            "images_valid_for_metrics": m.get("images_valid_for_metrics"),
            "images_total": m.get("images_total"),
            "images_binary_scored": m.get("images_binary_scored"),
            "images_uncertain_presence_abstained": m.get(
                "images_uncertain_presence_abstained"
            ),
            "image_level": il,
            "damage_level": dl,
            "validity": m.get("validity"),
        },
    }


def main() -> int:
    dev = json.loads(DEV.read_text(encoding="utf-8"))
    images = dev["images"]
    damaged = [k for k, v in images.items() if v.get("damage_present")]
    clean = [k for k, v in images.items() if not v.get("damage_present")]
    multi = {
        k: len(v.get("damages") or [])
        for k, v in images.items()
        if len(v.get("damages") or []) > 1
    }
    damage_units = sum(len(v.get("damages") or []) for v in images.values())
    assert len(images) == 14
    assert len(damaged) == 12 and len(clean) == 2 and damage_units == 15

    modes = {}
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    modes["A"] = check_mode(
        "A", (baseline.get("mode_summaries") or {}).get("A", {}).get("metrics") or {}
    )
    if LITE.is_file():
        lite = json.loads(LITE.read_text(encoding="utf-8"))
        for mode in ("B", "C"):
            mm = (
                (lite.get("mode_summaries") or {}).get(mode, {}).get("metrics")
            )
            if mm:
                modes[mode] = check_mode(mode, mm)

    audit = {
        "version": "p072.metrics_audit.v1",
        "generated_on": "2026-12-27",
        "no_model_predictions_opened_for_ground_truth": True,
        "no_api_calls": True,
        "dev14_denominators": {
            "photos_total": len(images),
            "photos_damaged": len(damaged),
            "photos_clean": len(clean),
            "damage_units_total": damage_units,
            "photos_with_multiple_damages": multi,
            "explanation": (
                "dev14 has 14 photo-level units and 15 damage-level units because three "
                "photos contain two manually labeled damages each (ind_FC_1, ind_FB_1, "
                "hard_existing_damage_01009): 2 clean*0 + 3 multi*2 + 9 single*1 = 15. "
                "Image-level metrics use 14 photos (12 damaged / 2 clean); full match uses "
                "15 damage units."
            ),
        },
        "metric_definitions": {
            "image_level": (
                "TP/FP/TN/FN over binary damage_present per valid photo; uncertain VLM "
                "answers are abstentions excluded from the binary denominator; "
                "precision=TP/(TP+FP); recall=TP/(TP+FN); F1 harmonic mean; "
                "FPR=FP/(FP+TN)."
            ),
            "full_match": (
                "GT damage unit matched if one predicted damage has a compatible type "
                "from acceptable_damage_types AND a part intersecting expected_part_groups; "
                "greedy one-to-one partial/full assignment per image; denominator=GT damage units."
            ),
            "type_part_any": (
                "gt_type_match/gt_part_match count a GT damage if ANY prediction matches "
                "type/part independently; they are not mutually exclusive and can be inflated "
                "by extra predictions; report alongside full match and matched-pair accuracy."
            ),
            "false_positives_on_clean": (
                "image-level FP counts a clean photo with any positive prediction; "
                "predictions_on_clean_images counts predicted damage units on clean photos "
                "and is a subset of unmatched_or_extra_predictions (do not add them)."
            ),
            "missed_damages": (
                "gt_missed_full = GT damage units without full match; image-level FN = "
                "damaged photo predicted negative (uncertain abstention is separate)."
            ),
        },
        "saved_metric_arithmetic_checks": modes,
        "audit_findings_and_proposed_fixes_without_retroactive_changes": [
            {
                "id": "M1_f1_can_hide_extra_damages",
                "finding": (
                    "Image-level F1 measures only presence per photo and does not penalize "
                    "extra predicted damages on already-positive photos. Example: Flash-Lite B "
                    "dev14 has F1=0.9565 but 12 unmatched/extra predictions, only 12/15 full "
                    "match, 26 total predictions for 15 GT damages."
                ),
                "proposed_fix": (
                    "Always report extra/unmatched predictions, predictions_on_clean_images, "
                    "full match and FPR next to F1; optionally add a damage-level precision/"
                    "recall (matched_predictions / predicted_damages_total). Do not alter old metrics."
                ),
            },
            {
                "id": "M2_type_part_any_inflated",
                "finding": (
                    "gt_type_match and gt_part_match use independent ANY-prediction flags, "
                    "so one extra prediction can satisfy multiple GT units and inflate recall "
                    "(CV shows type-any 15/15 while full match is 5/15)."
                ),
                "proposed_fix": (
                    "Keep historical numbers but add assignment-based metrics using only the "
                    "greedy matched pair (matched_type_match/matched_part_match); optionally "
                    "report both clearly labeled."
                ),
            },
            {
                "id": "M3_greedy_assignment_order",
                "finding": (
                    "score_image_predictions processes GT damages in order and greedily picks "
                    "the best remaining prediction; a partial match for an earlier GT could "
                    "consume a prediction that later would be a full match. Existing dev14 "
                    "results were computed with this rule and are preserved."
                ),
                "proposed_fix": (
                    "For a future benchmark version, use a two-pass full-match-first or "
                    "optimal bipartite assignment; report versioned metrics rather than "
                    "rewriting old results."
                ),
            },
            {
                "id": "M4_abstention_denominator",
                "finding": (
                    "For VLM modes, damage_present='uncertain' is excluded from image-level "
                    "TP/FP/TN/FN (denominator 13 for Flash-Lite B/C dev14, not 14). This is "
                    "intentional abstention handling but must be reported with coverage and "
                    "abstention count."
                ),
                "proposed_fix": (
                    "Always display images_binary_scored, images_valid_for_metrics, "
                    "images_uncertain_presence_abstained next to P/R/F1/FPR; keep abstention "
                    "separate from both positive and negative."
                ),
            },
            {
                "id": "M5_clean_subset_of_unmatched",
                "finding": (
                    "predictions_on_clean_images is included inside unmatched_or_extra_predictions; "
                    "adding them double counts clean-photo false alarms."
                ),
                "proposed_fix": (
                    "Label predictions_on_clean_images as a subset of extra predictions in reports."
                ),
            },
            {
                "id": "M6_valid_json_attempt_vs_final",
                "finding": (
                    "Live accounting valid_json_rate/valid_schema_rate are attempt-level "
                    "(Flash-Lite C 0.9333 = 14 parsed/15 attempts) while final saved responses "
                    "are 14/14 valid; schema_version normalization was done offline without new "
                    "API calls."
                ),
                "proposed_fix": (
                    "Report final-response validity and attempt-level validity separately; "
                    "do not treat retries as invalid final responses or hide them."
                ),
            },
            {
                "id": "M7_partial_run_denominator",
                "finding": (
                    "Partial runs (Flash B 6/14 valid) compute image/damage metrics only over "
                    "valid cached responses (GT damage denominator becomes 6, not 15). "
                    "Partial metrics are not directly comparable to full dev14."
                ),
                "proposed_fix": (
                    "Always report images_valid_for_metrics/images_total and use paired "
                    "same-photo comparisons for model comparison on partial coverage."
                ),
            },
            {
                "id": "M8_small_clean_sample_fpr",
                "finding": (
                    "dev14 has only 2 clean photos; one false positive gives FPR=0.5. FPR is "
                    "unstable and should be read together with absolute FP count and the final "
                    "independent holdout (which includes 10 clean/intact photos by coarse source labels)."
                ),
                "proposed_fix": (
                    "Report absolute FP/TN counts plus FPR; rely on larger independent holdout "
                    "after manual annotation."
                ),
            },
        ],
        "all_arithmetic_checks_passed": all(
            x.get("all_checks_passed") for x in modes.values()
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}")
    for name, x in modes.items():
        print(name, x["all_checks_passed"], x["checks"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
