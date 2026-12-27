"""P0.7 multimodal benchmark: modes A-E, metrics, provenance and reports.

Modes:
A. Existing CV pipeline only (saved P0.6 Fusion C + Car Parts + Mapping).
B. Vision LLM only on the original photo (no CV data).
C. Vision LLM + original photo + CV JSON.
D. Vision LLM + original photo + CV JSON + crops around CV detections.
E. Vision LLM verifier only for ambiguous CV candidates.

No model outputs are used as ground-truth labels. No repair cost is computed.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from vision_llm_providers import (
    PreparedImage,
    ProviderCallResult,
    VisionLLMProvider,
    prepare_crop,
    prepare_image,
)
from vision_llm_schemas import VerificationResult, VisionAnalysis
from vision_prompts import (
    SYSTEM_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
    build_analysis_prompt,
    build_cv_context,
    build_verification_prompt,
)
from multimodal_guard import (
    apply_verification_verdicts,
    extract_cv_findings,
    extract_llm_damages,
    match_cv_and_llm,
    normalize_cv_part,
    normalize_damage_type,
    part_groups_from_text,
    parts_match,
    select_ambiguous_candidates,
    types_match,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "eval_results_multimodal"
DEV_ANNOTATIONS_PATH = OUT_DIR / "annotations" / "dev_annotations.json"
FINAL_TEMPLATE_PATH = (
    OUT_DIR / "annotations" / "final_holdout_annotations_TEMPLATE.json"
)
FINAL_MANIFEST_PATH = OUT_DIR / "annotations" / "final_holdout_manifest.json"
PARTS_RESULTS_PATH = ROOT / "eval_results_parts_mapping" / "results.json"
FUSION_RESULTS_PATH = ROOT / "eval_results_fusion" / "results.json"


class FinalAnnotationsNotReadyError(RuntimeError):
    """Raised when final holdout metrics are requested before manual annotation."""


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_rows() -> dict[str, dict[str, Any]]:
    payload = load_json(PARTS_RESULTS_PATH)
    rows = {r["image_id"]: r for r in payload["results"] if "error" not in r}
    return rows


def load_dev_annotations() -> dict[str, Any]:
    return load_json(DEV_ANNOTATIONS_PATH)


def validate_final_annotations(annotations: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    meta = annotations.get("_meta") or {}
    if meta.get("fake_test") or meta.get("artifact_kind") == "fake_test":
        problems.append("fake_test_artifact_not_allowed_as_ground_truth")
    if meta.get("status") != "manually_verified":
        problems.append(f"meta_status={meta.get('status')}")
    images = annotations.get("images") or {}
    if not images:
        return problems + ["no_images_in_final_annotations"]
    allowed_types = set(
        (annotations.get("_meta") or {}).get("allowed_acceptable_damage_types")
        or [
            "scratch",
            "dent",
            "crack",
            "glass_shatter",
            "lamp_broken",
            "tire_flat",
            "breakage",
            "crushed",
            "paint_damage",
            "unknown",
        ]
    )
    for image_id, item in images.items():
        status = item.get("annotation_status")
        if status != "manually_verified":
            problems.append(f"{image_id}:annotation_status={status}")
        if item.get("damage_present") is None:
            problems.append(f"{image_id}:damage_present_missing")
        damages = item.get("damages")
        if not isinstance(damages, list):
            problems.append(f"{image_id}:damages_not_list")
            continue
        if item.get("damage_present") is False and damages:
            problems.append(f"{image_id}:no_damage_but_damages_nonempty")
        if item.get("damage_present") is True and not damages:
            problems.append(f"{image_id}:damage_present_but_no_damages")
        for i, d in enumerate(damages):
            if not d.get("acceptable_damage_types"):
                problems.append(f"{image_id}:d{i}:missing_acceptable_damage_types")
            else:
                for t in d["acceptable_damage_types"]:
                    if t not in allowed_types:
                        problems.append(f"{image_id}:d{i}:bad_damage_type:{t}")
            if not d.get("expected_part_groups"):
                problems.append(f"{image_id}:d{i}:missing_expected_part_groups")
    return problems


def load_annotations_for_split(split: str) -> dict[str, Any]:
    if split == "dev":
        return load_dev_annotations()
    if split == "final":
        if not FINAL_TEMPLATE_PATH.is_file():
            raise FinalAnnotationsNotReadyError("final_annotation_template_missing")
        annotations = load_json(FINAL_TEMPLATE_PATH)
        problems = validate_final_annotations(annotations)
        if problems:
            raise FinalAnnotationsNotReadyError(
                "final_holdout_annotations_not_ready:" + ";".join(problems[:5])
            )
        return annotations
    raise ValueError(f"unknown_split:{split}")


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    k = (len(ordered) - 1) * pct
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    value = ordered[lo] * (1 - frac) + ordered[hi] * frac
    return round(value, 2)


def _ratio(num: int, den: int) -> float | None:
    if den == 0:
        return None
    return round(num / den, 4)


def _latency_stats(values: list[float]) -> dict[str, Any]:
    vals = [float(v) for v in values if isinstance(v, (int, float))]
    if not vals:
        return {
            "n": 0,
            "avg_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    return {
        "n": len(vals),
        "avg_ms": round(statistics.mean(vals), 2),
        "median_ms": round(statistics.median(vals), 2),
        "p95_ms": _percentile(vals, 0.95),
        "min_ms": round(min(vals), 2),
        "max_ms": round(max(vals), 2),
    }


def _gt_damage_type_match(gt_types: list[str], pred_type: str) -> bool:
    pred = normalize_damage_type(pred_type)
    for gt in gt_types:
        if types_match(gt, pred) in {"exact_type", "compatible_type"}:
            return True
    return False


def _predicted_items_from_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for m in (row.get("mapping") or {}).get("mappings") or []:
        primary = m.get("primary_part") or {}
        part_label = primary.get("part_label")
        items.append(
            {
                "source": "cv_pipeline",
                "damage_index": m.get("damage_index"),
                "damage_type": m.get("damage_label"),
                "canonical_type": normalize_damage_type(m.get("damage_label")),
                "part_name": part_label,
                "part_groups": (
                    [normalize_cv_part(part_label)]
                    if normalize_cv_part(part_label) != "unknown"
                    else ["unknown"]
                ),
                "mapping_status": m.get("status"),
                "confidence_uncalibrated": m.get("damage_confidence"),
                "bbox_xyxy": m.get("damage_bbox_xyxy"),
            }
        )
    return items


def _predicted_items_from_analysis(analysis: Any) -> list[dict[str, Any]]:
    out = []
    for d in extract_llm_damages(analysis):
        out.append(
            {
                "source": "vision_llm",
                "damage_index": d.get("index"),
                "damage_type": d.get("damage_type"),
                "canonical_type": d.get("canonical_type"),
                "part_name": d.get("part_name"),
                "part_groups": d.get("part_groups") or ["unknown"],
                "certainty": d.get("certainty"),
                "visible_severity": d.get("visible_severity"),
                "artifact_likelihood": d.get("artifact_likelihood"),
                "approximate_location": d.get("approximate_location"),
            }
        )
    return out


def score_image_predictions(
    annotation: dict[str, Any], predicted: list[dict[str, Any]]
) -> dict[str, Any]:
    """Score one image's damage-level predictions against manual annotations."""

    gt_damages = annotation.get("damages") or []
    used_pred: set[int] = set()
    gt_details: list[dict[str, Any]] = []
    matched_pairs: list[dict[str, Any]] = []

    # Greedy full matches first (type + part), then partial matches.
    for gi, gt in enumerate(gt_damages):
        acceptable = gt.get("acceptable_damage_types") or []
        expected_parts = set(gt.get("expected_part_groups") or [])
        best_idx: int | None = None
        best_score = 0
        for pi, pred in enumerate(predicted):
            if pi in used_pred:
                continue
            type_ok = _gt_damage_type_match(acceptable, pred.get("canonical_type"))
            part_ok = bool(set(pred.get("part_groups") or []) & expected_parts)
            score = (2 if type_ok else 0) + (1 if part_ok else 0)
            if score > best_score:
                best_score = score
                best_idx = pi
        # Independent "any prediction matches type/part" flags (not mutually
        # exclusive; extra detections can inflate type recall).
        any_type = any(
            _gt_damage_type_match(acceptable, p.get("canonical_type"))
            for p in predicted
        )
        any_part = any(
            bool(set(p.get("part_groups") or []) & expected_parts)
            for p in predicted
        )
        detail = {
            "gt_id": gt.get("id"),
            "description": gt.get("description"),
            "acceptable_damage_types": acceptable,
            "expected_part_groups": sorted(expected_parts),
            "matched_prediction_index": best_idx,
            "full_match": False,
            "type_match": any_type,
            "part_match": any_part,
        }
        if best_idx is not None:
            pred = predicted[best_idx]
            type_ok = _gt_damage_type_match(acceptable, pred.get("canonical_type"))
            part_ok = bool(set(pred.get("part_groups") or []) & expected_parts)
            full = type_ok and part_ok
            if full or type_ok or part_ok:
                used_pred.add(best_idx)
                detail["full_match"] = full
                detail["matched_full_match"] = full
                detail["matched_type_match"] = type_ok
                detail["matched_part_match"] = part_ok
                matched_pairs.append(
                    {
                        "gt_id": gt.get("id"),
                        "prediction_index": best_idx,
                        "full_match": full,
                        "type_match": type_ok,
                        "part_match": part_ok,
                        "predicted_type": pred.get("canonical_type"),
                        "predicted_part": pred.get("part_name"),
                    }
                )
        gt_details.append(detail)

    unmatched_predictions = [
        p for i, p in enumerate(predicted) if i not in used_pred
    ]
    return {
        "gt_damages": gt_details,
        "matched_pairs": matched_pairs,
        "unmatched_predictions": unmatched_predictions,
        "gt_total": len(gt_damages),
        "gt_full_match": sum(1 for g in gt_details if g["full_match"]),
        "gt_type_match": sum(1 for g in gt_details if g["type_match"]),
        "gt_part_match": sum(1 for g in gt_details if g["part_match"]),
        "gt_missed_full": sum(1 for g in gt_details if not g["full_match"]),
    }


def evaluate_mode_a(
    annotations: dict[str, Any], rows: dict[str, dict[str, Any]], *, split: str
) -> dict[str, Any]:
    images = annotations["images"]
    per_image: list[dict[str, Any]] = []
    latencies: list[float] = []
    total_findings = 0
    for image_id in sorted(images):
        ann = images[image_id]
        row = rows[image_id]
        predicted = _predicted_items_from_row(row)
        total_findings += len(predicted)
        presence = len(predicted) > 0
        score = score_image_predictions(ann, predicted)
        mapping = row.get("mapping") or {}
        latencies.append(row.get("total_latency_ms") or 0.0)
        per_image.append(
            {
                "image_id": image_id,
                "mode": "A",
                "image_path": ann.get("image_path") or row.get("image_path"),
                "gt_damage_present": bool(ann.get("damage_present")),
                "predicted_damage_present": presence,
                "predicted_damages": predicted,
                "gt_damages_count": len(ann.get("damages") or []),
                "scoring": score,
                "mapping_status_counts": mapping.get("status_counts") or {},
                "cv_mapping_needs_review_count": mapping.get("needs_review_count"),
                "warnings": list(row.get("warnings") or []),
                "latency_ms": row.get("total_latency_ms"),
                "fusion_latency_ms": row.get("fusion_latency_ms"),
                "parts_latency_ms": row.get("parts_latency_ms"),
            }
        )
    metrics = evaluate_prediction_records(
        annotations,
        per_image,
        mode="A",
        provider="cv_pipeline",
        model_id=f"fusion:{annotations.get('_meta', {}).get('fusion_strategy', 'C')}+car_parts",
        is_mock=False,
        latency_values=latencies,
        api_requests=0,
        api_calls=0,
        tokens=None,
        valid_json_rate=None,
        valid_schema_rate=None,
        accounting=None,
        split=split,
    )
    return {
        "mode": "A",
        "description": "Existing CV pipeline only (saved P0.6 Fusion C + Car Parts + Mapping).",
        "metrics": metrics,
        "per_image": per_image,
        "totals": {
            "predicted_findings": total_findings,
            "api_requests": 0,
            "api_calls": 0,
        },
    }


def evaluate_prediction_records(
    annotations: dict[str, Any],
    per_image: list[dict[str, Any]],
    *,
    mode: str,
    provider: str | None,
    model_id: str | None,
    is_mock: bool,
    latency_values: list[float],
    api_requests: int | None,
    api_calls: int | None,
    tokens: dict[str, Any] | None,
    valid_json_rate: float | None,
    valid_schema_rate: float | None,
    accounting: dict[str, Any] | None,
    split: str,
) -> dict[str, Any]:
    """Generic metrics computation from per-image records for modes A-D."""

    images = annotations["images"]
    valid_records = [
        r
        for r in per_image
        if mode == "A"
        or (
            r.get("analysis") is not None
            and not r.get("error_kind")
        )
    ]
    tp = fp = tn = fn = 0
    binary_scored_images = 0
    uncertain_presence_images = 0
    abstained_damaged_images = 0
    abstained_clean_images = 0
    gt_total = gt_full = gt_type = gt_part = 0
    matched_predictions = 0
    type_correct_matched = 0
    part_correct_matched = 0
    predicted_total = 0
    unmatched_predictions = 0
    predictions_on_clean = 0
    missed_gt = 0
    per_image_metrics: list[dict[str, Any]] = []

    for rec in valid_records:
        image_id = rec["image_id"]
        ann = images[image_id]
        gt_present = bool(ann.get("damage_present"))
        u = rec.get("uncertainty") or {}
        uncertain_presence = (
            mode != "A" and u.get("damage_present") == "uncertain"
        )
        pred_present = bool(rec.get("predicted_damage_present"))
        presence_outcome: str
        if uncertain_presence:
            uncertain_presence_images += 1
            if gt_present:
                abstained_damaged_images += 1
            else:
                abstained_clean_images += 1
            presence_outcome = "UNCERTAIN_ABSTAIN"
        else:
            binary_scored_images += 1
            if gt_present and pred_present:
                tp += 1
                presence_outcome = "TP"
            elif gt_present and not pred_present:
                fn += 1
                presence_outcome = "FN"
            elif not gt_present and pred_present:
                fp += 1
                presence_outcome = "FP"
            else:
                tn += 1
                presence_outcome = "TN"

        predicted = rec.get("predicted_damages") or []
        predicted_total += len(predicted)
        score = rec.get("scoring") or score_image_predictions(ann, predicted)
        gt_total += score.get("gt_total", 0)
        gt_full += score.get("gt_full_match", 0)
        gt_type += score.get("gt_type_match", 0)
        gt_part += score.get("gt_part_match", 0)
        missed_gt += score.get("gt_missed_full", 0)
        pairs = score.get("matched_pairs") or []
        matched_predictions += len(pairs)
        type_correct_matched += sum(1 for p in pairs if p.get("type_match"))
        part_correct_matched += sum(1 for p in pairs if p.get("part_match"))
        unmatched = score.get("unmatched_predictions") or []
        unmatched_predictions += len(unmatched)
        if not gt_present:
            predictions_on_clean += len(predicted)
        per_image_metrics.append(
            {
                "image_id": image_id,
                "gt_damage_present": gt_present,
                "predicted_damage_present": (
                    None if uncertain_presence else pred_present
                ),
                "presence_outcome": presence_outcome,
                "predicted_damages_count": len(predicted),
                "gt_damages_count": score.get("gt_total", 0),
                "gt_full_match": score.get("gt_full_match", 0),
                "gt_missed_full": score.get("gt_missed_full", 0),
                "unmatched_predictions": len(unmatched),
                "difficulty_tags": ann.get("difficulty_tags") or [],
                "uncertainty": rec.get("uncertainty", {}),
                "error_kind": rec.get("error_kind"),
            }
        )

    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    fpr = _ratio(fp, fp + tn)

    # --- P0.9: explicit coverage / selective / end-to-end metrics ----------
    # Selective metrics (legacy `image_level`) are computed ONLY on binary
    # scored images: abstained images are excluded from BOTH numerator and
    # denominator. This makes selective recall/F1 not directly comparable
    # between modes with different abstention counts (the P0.8 denominator
    # mismatch: A scored 14/14, B/F scored 13/14).
    #
    # End-to-end policy (explicit): an abstention counts as "no damage
    # reported" (predicted negative). Abstention is therefore NEVER a
    # successful damage detection:
    #   - abstained damaged image -> end-to-end FN (a miss);
    #   - abstained clean image  -> end-to-end TN (no false alarm raised);
    # An abstention is NOT treated as a correct "clean" classification either:
    # the mode simply made no positive claim, which is why precision is
    # unaffected (no positive prediction was emitted).
    # End-to-end denominators are identical across all modes on the same
    # split: every valid image is scored.
    total_available = len(images)
    failed_or_invalid = total_available - len(valid_records)
    gt_damaged_images = sum(
        1 for r in valid_records if bool(images[r["image_id"]].get("damage_present"))
    )
    gt_clean_images = len(valid_records) - gt_damaged_images
    e2e_tp = tp
    e2e_fp = fp
    e2e_fn = fn + abstained_damaged_images
    e2e_tn = tn + abstained_clean_images
    e2e_precision = _ratio(e2e_tp, e2e_tp + e2e_fp)
    e2e_recall = _ratio(e2e_tp, e2e_tp + e2e_fn)
    e2e_f1 = (
        round(2 * e2e_precision * e2e_recall / (e2e_precision + e2e_recall), 4)
        if e2e_precision is not None
        and e2e_recall is not None
        and (e2e_precision + e2e_recall) > 0
        else None
    )
    e2e_fpr = _ratio(e2e_fp, e2e_fp + e2e_tn)
    coverage_block = {
        "total_images": total_available,
        "valid_images": len(valid_records),
        "failed_or_invalid": failed_or_invalid,
        "binary_scored": binary_scored_images,
        "abstained": uncertain_presence_images,
        "abstained_damaged": abstained_damaged_images,
        "abstained_clean": abstained_clean_images,
        "coverage": _ratio(binary_scored_images, len(valid_records)),
        "gt_damaged_images": gt_damaged_images,
        "gt_clean_images": gt_clean_images,
    }
    selective_block = {
        "policy": "abstained_images_excluded_from_numerator_and_denominator",
        "images_scored": binary_scored_images,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "selective_precision": precision,
        "selective_recall": recall,
        "selective_f1": f1,
        "selective_false_positive_rate": fpr,
        "comparability_warning": (
            "Selective denominators differ between modes when abstention counts "
            "differ; use image_level_end_to_end for cross-mode comparison."
        ),
    }
    end_to_end_block = {
        "abstention_policy": (
            "abstain_counts_as_no_damage_reported: abstention is never a "
            "successful damage detection (damaged->FN) and is not treated as a "
            "clean classification success either; it simply emits no positive "
            "claim (clean->TN, precision unaffected)."
        ),
        "images_scored": len(valid_records),
        "denominator_damaged_images": gt_damaged_images,
        "denominator_clean_images": gt_clean_images,
        "TP": e2e_tp,
        "FP": e2e_fp,
        "TN": e2e_tn,
        "FN": e2e_fn,
        "precision": e2e_precision,
        "damage_detection_recall": e2e_recall,
        "f1": e2e_f1,
        "false_positive_rate": e2e_fpr,
        "same_denominators_for_all_modes": True,
    }

    uncertainty_counts = {
        "damage_present_uncertain": 0,
        "photo_insufficient": 0,
        "additional_views_recommended": 0,
        "uncertainty_level_high": 0,
        "uncertainty_level_medium": 0,
        "uncertainty_level_low": 0,
        "hard_cases_total": 0,
        "hard_cases_flagged_uncertain": 0,
    }
    for rec in valid_records:
        u = rec.get("uncertainty") or {}
        if u.get("damage_present") == "uncertain":
            uncertainty_counts["damage_present_uncertain"] += 1
        if u.get("photo_sufficient") is False:
            uncertainty_counts["photo_insufficient"] += 1
        if u.get("additional_views_recommended"):
            uncertainty_counts["additional_views_recommended"] += 1
        level = u.get("uncertainty_level")
        if level in {"high", "medium", "low"}:
            uncertainty_counts[f"uncertainty_level_{level}"] += 1
        ann = images[rec["image_id"]]
        if ann.get("difficulty_tags"):
            uncertainty_counts["hard_cases_total"] += 1
            flagged = (
                u.get("photo_sufficient") is False
                or u.get("damage_present") == "uncertain"
                or level in {"high", "medium"}
                or u.get("additional_views_recommended") is True
            )
            if flagged:
                uncertainty_counts["hard_cases_flagged_uncertain"] += 1

    metrics = {
        "mode": mode,
        "split": split,
        "provider": provider,
        "model_id": model_id,
        "is_mock": is_mock,
        "quality_claim": (
            "none_offline_self_test_only" if is_mock else "experimental_small_dev_sample"
        ),
        "images_total": total_available,
        "images_valid_for_metrics": len(valid_records),
        "images_failed_or_invalid": failed_or_invalid,
        "images_binary_scored": binary_scored_images,
        "images_uncertain_presence_abstained": uncertain_presence_images,
        "image_level": {
            "TP": tp,
            "FP": fp,
            "TN": tn,
            "FN": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": fpr,
            "uncertain_abstained_excluded_from_binary_metrics": uncertain_presence_images,
            "semantics": "selective_metrics_abstained_images_excluded",
        },
        "coverage": coverage_block,
        "image_level_selective": selective_block,
        "image_level_end_to_end": end_to_end_block,
        "damage_level": {
            "gt_damages_total": gt_total,
            "gt_full_match": gt_full,
            "gt_full_match_recall": _ratio(gt_full, gt_total),
            "gt_type_match": gt_type,
            "gt_type_recall": _ratio(gt_type, gt_total),
            "gt_part_match": gt_part,
            "gt_part_recall": _ratio(gt_part, gt_total),
            "gt_missed_full": missed_gt,
            "predicted_damages_total": predicted_total,
            "matched_predictions": matched_predictions,
            "type_correct_among_matched": type_correct_matched,
            "part_correct_among_matched": part_correct_matched,
            "damage_type_accuracy_among_matched": _ratio(
                type_correct_matched, matched_predictions
            ),
            "damage_part_accuracy_among_matched": _ratio(
                part_correct_matched, matched_predictions
            ),
            "unmatched_or_extra_predictions": unmatched_predictions,
            "predictions_on_clean_images": predictions_on_clean,
        },
        "uncertainty_handling": (
            uncertainty_counts if mode != "A" else {
                "uncertainty_handling_supported": False,
                "note": (
                    "CV pipeline has no calibrated uncertainty output; mapping needs_review "
                    "is reported separately per image."
                ),
                "cv_mapping_needs_review_total": sum(
                    int((r.get("cv_mapping_needs_review_count") or 0))
                    for r in per_image
                ),
            }
        ),
        "validity": {
            "valid_json_rate": valid_json_rate,
            "valid_schema_rate": valid_schema_rate,
            "api_calls": api_calls,
            "api_requests": api_requests,
        },
        "latency": _latency_stats(latency_values),
        "tokens": tokens,
        "accounting": accounting,
        "localization_metrics": (
            "not_computed_no_suitable_ground_truth_boxes_for_vlm"
            if mode != "A"
            else "existing_cv_bbox_metrics_not_recomputed_here_see_P05"
        ),
        "per_image_metrics": per_image_metrics,
    }
    if is_mock:
        metrics["mock_warning"] = (
            "Offline mock provider is deterministic plumbing test only; "
            "these numbers are NOT Vision LLM quality results."
        )
    return metrics


def evaluate_mode_e_records(
    annotations: dict[str, Any],
    per_image: list[dict[str, Any]],
    *,
    provider: str | None,
    model_id: str | None,
    is_mock: bool,
    accounting: dict[str, Any] | None,
    split: str,
) -> dict[str, Any]:
    images = annotations["images"]
    verdict_counts: dict[str, int] = {}
    candidate_total = 0
    candidate_gt_supported = 0
    candidate_gt_unsupported = 0
    supported_on_gt_supported = 0
    rejected_on_gt_unsupported = 0
    supported_on_gt_unsupported = 0
    rejected_on_gt_supported = 0
    uncertain_or_insufficient = 0
    missing_verdicts = 0
    extra_verdicts = 0
    api_calls = 0
    api_requests = 0
    latencies: list[float] = []
    skipped = 0
    errors = 0
    per_image_summary = []
    for rec in per_image:
        api_requests += int(rec.get("api_requests") or 0)
        if rec.get("skipped"):
            skipped += 1
            per_image_summary.append(
                {
                    "image_id": rec["image_id"],
                    "skipped": True,
                    "skipped_reason": rec.get("skipped_reason"),
                    "api_requests": 0,
                }
            )
            continue
        api_calls += int(rec.get("api_calls") or 0)
        if rec.get("latency_ms") is not None:
            latencies.append(float(rec["latency_ms"]))
        if rec.get("error_kind"):
            errors += 1
        ver = rec.get("verification") or {}
        if rec.get("verification_missing_verdicts"):
            missing_verdicts += len(rec["verification_missing_verdicts"])
        if rec.get("verification_extra_verdicts"):
            extra_verdicts += len(rec["verification_extra_verdicts"])
        ann = images[rec["image_id"]]
        image_candidates = []
        for item in ver.get("candidates") or []:
            candidate = item.get("candidate") or {}
            verdict = (item.get("verdict") or {}).get("verdict")
            candidate_total += 1
            if verdict:
                verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
            cv_type = normalize_damage_type(candidate.get("cv_label"))
            cv_part = candidate.get("primary_part")
            gt_supported = False
            for gt in ann.get("damages") or []:
                type_ok = _gt_damage_type_match(
                    gt.get("acceptable_damage_types") or [], cv_type
                )
                part_ok = normalize_cv_part(cv_part) in set(
                    gt.get("expected_part_groups") or []
                )
                if type_ok and part_ok:
                    gt_supported = True
                    break
            if gt_supported:
                candidate_gt_supported += 1
            else:
                candidate_gt_unsupported += 1
            if verdict == "supported" and gt_supported:
                supported_on_gt_supported += 1
            if verdict == "not_supported" and not gt_supported:
                rejected_on_gt_unsupported += 1
            if verdict == "supported" and not gt_supported:
                supported_on_gt_unsupported += 1
            if verdict == "not_supported" and gt_supported:
                rejected_on_gt_supported += 1
            if verdict in {"uncertain", "insufficient_evidence"}:
                uncertain_or_insufficient += 1
            image_candidates.append(
                {
                    "candidate_id": candidate.get("candidate_id"),
                    "cv_label": candidate.get("cv_label"),
                    "primary_part": cv_part,
                    "verdict": verdict,
                    "gt_supported_by_manual_annotation": gt_supported,
                }
            )
        per_image_summary.append(
            {
                "image_id": rec["image_id"],
                "skipped": False,
                "candidate_count": len(image_candidates),
                "candidates": image_candidates,
                "photo_insufficient": ver.get("photo_insufficient"),
                "additional_photos_needed": ver.get("additional_photos_needed"),
                "error_kind": rec.get("error_kind"),
            }
        )
    metrics = {
        "mode": "E",
        "split": split,
        "provider": provider,
        "model_id": model_id,
        "is_mock": is_mock,
        "quality_claim": (
            "none_offline_self_test_only" if is_mock else "experimental_small_dev_sample"
        ),
        "images_total": len(images),
        "images_processed": len(per_image),
        "images_skipped_no_ambiguous_candidates": skipped,
        "images_with_api_call": sum(
            1 for r in per_image if not r.get("skipped")
        ),
        "errors": errors,
        "api_calls": api_calls,
        "api_requests": api_requests,
        "valid_json_rate": (
            accounting.get("json_parsed_responses", 0) / accounting["attempts"]
            if accounting and accounting.get("attempts")
            else None
        ),
        "valid_schema_rate": (
            accounting.get("schema_valid_responses", 0) / accounting["attempts"]
            if accounting and accounting.get("attempts")
            else None
        ),
        "latency": _latency_stats(latencies),
        "tokens": {
            "prompt_tokens": accounting.get("prompt_tokens") if accounting else None,
            "completion_tokens": accounting.get("completion_tokens") if accounting else None,
            "total_tokens": accounting.get("total_tokens") if accounting else None,
        },
        "accounting": accounting,
        "candidate_verification": {
            "candidates_total": candidate_total,
            "verdict_counts": verdict_counts,
            "missing_verdicts": missing_verdicts,
            "extra_verdicts": extra_verdicts,
            "candidates_gt_supported_by_manual_annotation": candidate_gt_supported,
            "candidates_gt_unsupported_by_manual_annotation": candidate_gt_unsupported,
            "supported_on_gt_supported": supported_on_gt_supported,
            "not_supported_on_gt_unsupported": rejected_on_gt_unsupported,
            "supported_on_gt_unsupported": supported_on_gt_unsupported,
            "not_supported_on_gt_supported": rejected_on_gt_supported,
            "supported_rate_on_gt_unsupported_cv": _ratio(
                supported_on_gt_unsupported, candidate_gt_unsupported
            ),
            "supported_rate_on_gt_supported_cv": _ratio(
                supported_on_gt_supported, candidate_gt_supported
            ),
            "uncertain_or_insufficient": uncertain_or_insufficient,
            "note": (
                "Manual GT is small and not exhaustive; verdict counts are not calibrated "
                "probabilities and agreement is not proof of correctness."
            ),
        },
        "per_image": per_image_summary,
    }
    if is_mock:
        metrics["mock_warning"] = (
            "Offline mock provider is plumbing test only; NOT Vision LLM quality results."
        )
    return metrics


def _prep_info(img: PreparedImage) -> dict[str, Any]:
    return {
        "label": img.label,
        "width": img.width,
        "height": img.height,
        "original_width": img.original_width,
        "original_height": img.original_height,
        "resized": img.resized,
        "bytes": len(img.data),
        "mime_type": img.mime_type,
        "source_bbox": list(img.source_bbox) if img.source_bbox else None,
    }


def _uncertainty_from_analysis(analysis: Any) -> dict[str, Any]:
    if analysis is None:
        return {}
    data = analysis.model_dump() if hasattr(analysis, "model_dump") else analysis
    return {
        "image_quality": data.get("image_quality"),
        "photo_sufficient": data.get("photo_sufficient"),
        "damage_present": data.get("damage_present"),
        "additional_views_recommended": data.get("additional_views_recommended"),
        "uncertainty_level": data.get("uncertainty_level"),
        "uncertainty_reasons": data.get("uncertainty_reasons") or [],
        "insufficiency_reasons": data.get("insufficiency_reasons") or [],
    }


def _runner_crops(
    image_bytes: bytes,
    findings: list[dict[str, Any]],
    *,
    max_crops: int,
    max_crop_side: int,
) -> tuple[list[PreparedImage], list[str]]:
    crops: list[PreparedImage] = []
    warnings: list[str] = []
    for f in findings[:max_crops]:
        bbox = f.get("bbox_xyxy")
        if not bbox or len(bbox) != 4:
            continue
        label = f"cv_finding_{f.get('index', len(crops))}_crop"
        try:
            crop = prepare_crop(image_bytes, bbox, label=label, max_side=max_crop_side)
            crops.append(crop)
        except Exception as exc:
            warnings.append(f"crop_failed:{label}:{type(exc).__name__}")
    return crops, warnings


def run_mode_live(
    provider: VisionLLMProvider,
    mode: str,
    annotations: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    *,
    split: str,
    max_images: int | None = None,
    max_crops: int = 4,
    output_path: Path | None = None,
    verbose: bool = False,
    abort_on_rate_limit: bool = False,
) -> dict[str, Any]:
    """Run one mode (B/C/D/E) with a provider over annotations images."""

    mode = mode.upper()
    if mode not in {"B", "C", "D", "E"}:
        raise ValueError(f"unknown_mode:{mode}")
    image_ids = sorted(annotations["images"])
    if max_images is not None:
        image_ids = image_ids[: max(0, int(max_images))]
    per_image: list[dict[str, Any]] = []
    aborted_reason: str | None = None
    started = time.time()
    run_meta = {
        "version": "p07.run.v1",
        "split": split,
        "mode": mode,
        "provider": provider.provider_name,
        "model_id": provider.model_id,
        "is_mock": provider.is_mock,
        "quality_claim": (
            "none_offline_self_test_only" if provider.is_mock else "experimental_live_run"
        ),
        "started_unix": started,
        "requested_images": len(image_ids),
        "total_split_images": len(annotations["images"]),
        "max_crops_per_image": max_crops,
        "provider_model_info": provider.model_info(),
        "not_calibrated_probability": True,
        "repair_cost_computed": False,
    }
    payload: dict[str, Any] = {
        "run_meta": run_meta,
        "accounting": provider.accounting.snapshot(),
        "results": per_image,
        "aborted_reason": aborted_reason,
    }

    for idx, image_id in enumerate(image_ids, start=1):
        ann = annotations["images"][image_id]
        row = rows[image_id]
        image_path = ROOT / (ann.get("image_path") or row.get("image_path"))
        raw_bytes = image_path.read_bytes()
        try:
            orig = prepare_image(
                raw_bytes,
                max_side=provider.max_image_side,
                max_bytes=provider.max_image_bytes,
                label="original",
            )
        except Exception as exc:
            per_image.append(
                {
                    "image_id": image_id,
                    "mode": mode,
                    "error_kind": "image_preparation_error",
                    "error": f"{type(exc).__name__}:{exc}",
                    "predicted_damage_present": None,
                    "analysis": None,
                    "api_requests": 0,
                    "api_calls": 0,
                    "images_sent": 0,
                }
            )
            payload["accounting"] = provider.accounting.snapshot()
            if output_path:
                write_json(output_path, payload)
            continue

        crops: list[PreparedImage] = []
        prep_warnings: list[str] = []
        record: dict[str, Any] = {
            "image_id": image_id,
            "mode": mode,
            "image_path": str(ann.get("image_path") or row.get("image_path")),
            "original_prep": _prep_info(orig),
            "crop_preps": [],
            "prep_warnings": prep_warnings,
            "api_calls": 0,
            "api_requests": 0,
            "latency_ms": None,
            "error_kind": None,
            "error": None,
            "analysis": None,
            "predicted_damage_present": None,
            "predicted_damages": [],
            "uncertainty": {},
            "guard": None,
            "verification": None,
            "skipped": False,
            "skipped_reason": None,
        }

        if mode == "E":
            candidates = select_ambiguous_candidates(row)
            if not candidates:
                record["skipped"] = True
                record["skipped_reason"] = "no_ambiguous_candidates"
                per_image.append(record)
                payload["accounting"] = provider.accounting.snapshot()
                if output_path:
                    write_json(output_path, payload)
                continue
            crop_findings = [
                {
                    "index": c.get("cv_finding_index"),
                    "bbox_xyxy": c.get("bbox_xyxy"),
                }
                for c in candidates
            ]
            crops, warnings = _runner_crops(
                raw_bytes,
                crop_findings,
                max_crops=min(max_crops, len(candidates)),
                max_crop_side=min(provider.max_image_side, 768),
            )
            prep_warnings.extend(warnings)
            crop_labels = [c.label or "" for c in crops]
            record["crop_preps"] = [_prep_info(c) for c in crops]
            prompt = build_verification_prompt(candidates, crop_labels=crop_labels)
            images = [orig] + crops
            metadata = {
                "image_id": image_id,
                "mode": "E",
                "candidates": candidates,
            }
            record["candidates"] = candidates
            record["api_calls"] = 1
            call: ProviderCallResult[VerificationResult] = provider.generate_structured(
                images,
                prompt,
                VerificationResult,
                mode="E",
                metadata=metadata,
                system_prompt=VERIFIER_SYSTEM_PROMPT,
                max_output_tokens=2048,
            )
        else:
            cv_ctx: dict[str, Any] | None = None
            if mode in {"C", "D"}:
                cv_ctx = build_cv_context(row)
            if mode == "D" and cv_ctx is not None:
                findings_for_crops = [
                    {
                        "index": f.get("index"),
                        "bbox_xyxy": f.get("bbox_xyxy"),
                    }
                    for f in cv_ctx.get("cv_findings") or []
                ]
                crops, warnings = _runner_crops(
                    raw_bytes,
                    findings_for_crops,
                    max_crops=max_crops,
                    max_crop_side=min(provider.max_image_side, 768),
                )
                prep_warnings.extend(warnings)
                record["crop_preps"] = [_prep_info(c) for c in crops]
            crop_labels = [c.label or "" for c in crops]
            prompt = build_analysis_prompt(
                mode,
                cv_context=cv_ctx,
                crop_labels=crop_labels if mode == "D" else None,
            )
            images = [orig] + (crops if mode == "D" else [])
            metadata = {
                "image_id": image_id,
                "mode": mode,
                # Mode B metadata deliberately contains no CV context.
                **({"cv_context": cv_ctx} if mode in {"C", "D"} else {}),
                **({"crop_labels": crop_labels} if mode == "D" else {}),
            }
            record["api_calls"] = 1
            call = provider.generate_structured(
                images,
                prompt,
                VisionAnalysis,
                mode=mode,
                metadata=metadata,
                system_prompt=SYSTEM_PROMPT,
                max_output_tokens=2048,
            )

        record["api_requests"] = call.attempts
        record["latency_ms"] = call.latency_ms
        record["call"] = call.to_dict(include_raw=True)
        record["error_kind"] = call.error_kind
        record["error"] = call.error
        record["model_returned"] = call.model_returned
        record["images_sent"] = call.images_count

        if mode == "E":
            if call.ok and call.parsed is not None:
                verification = apply_verification_verdicts(
                    record["candidates"],
                    call.parsed,
                    provider=provider.provider_name,
                    model_id=provider.model_id,
                )
                record["verification"] = verification
                record["verification_missing_verdicts"] = verification[
                    "missing_verdicts"
                ]
                record["verification_extra_verdicts"] = verification["extra_verdicts"]
            else:
                record["verification_missing_verdicts"] = [
                    c["candidate_id"] for c in record["candidates"]
                ]
        else:
            if call.ok and call.parsed is not None:
                analysis: VisionAnalysis = call.parsed
                record["analysis"] = analysis.model_dump()
                record["predicted_damage_present"] = (
                    True
                    if analysis.damage_present == "yes"
                    else False
                    if analysis.damage_present == "no"
                    else None
                )
                predicted = _predicted_items_from_analysis(analysis)
                record["predicted_damages"] = predicted
                record["scoring"] = score_image_predictions(ann, predicted)
                record["uncertainty"] = _uncertainty_from_analysis(analysis)
                record["guard"] = match_cv_and_llm(
                    row,
                    analysis,
                    mode=mode,
                    provider=provider.provider_name,
                    model_id=provider.model_id,
                )

        per_image.append(record)
        payload["accounting"] = provider.accounting.snapshot()
        if output_path:
            write_json(output_path, payload)
        if verbose:
            print(
                f"[{mode}] {idx}/{len(image_ids)} {image_id} "
                f"ok={call.ok} err={call.error_kind} attempts={call.attempts} "
                f"latency_ms={call.latency_ms}",
                flush=True,
            )
        if not call.ok and (
            call.error_kind in {
                "auth_or_region_denied",
                "model_or_endpoint_not_found",
                "bad_request",
            }
            or (abort_on_rate_limit and call.error_kind == "rate_limited")
        ):
            aborted_reason = f"aborted_after_non_retryable_error:{call.error_kind}"
            payload["aborted_reason"] = aborted_reason
            if output_path:
                write_json(output_path, payload)
            break

    payload["accounting"] = provider.accounting.snapshot()
    payload["run_meta"]["finished_unix"] = time.time()
    payload["run_meta"]["processed_images"] = len(per_image)
    payload["aborted_reason"] = aborted_reason
    return payload


def summarize_run_payload(
    payload: dict[str, Any], annotations: dict[str, Any]
) -> dict[str, Any]:
    mode = payload["run_meta"]["mode"]
    split = payload["run_meta"]["split"]
    provider = payload["run_meta"]["provider"]
    model_id = payload["run_meta"]["model_id"]
    is_mock = bool(payload["run_meta"].get("is_mock"))
    accounting = payload.get("accounting") or {}
    results = payload.get("results") or []

    if mode == "E":
        metrics = evaluate_mode_e_records(
            annotations,
            results,
            provider=provider,
            model_id=model_id,
            is_mock=is_mock,
            accounting=accounting,
            split=split,
        )
    else:
        latency_values = [
            float(r["latency_ms"]) for r in results if r.get("latency_ms") is not None
        ]
        api_requests = int(accounting.get("attempts") or 0)
        api_calls = int(accounting.get("successful_calls") or 0) + int(
            accounting.get("failed_calls") or 0
        )
        attempts = accounting.get("attempts") or 0
        valid_json_rate = (
            round((accounting.get("json_parsed_responses") or 0) / attempts, 4)
            if attempts
            else None
        )
        valid_schema_rate = (
            round((accounting.get("schema_valid_responses") or 0) / attempts, 4)
            if attempts
            else None
        )
        metrics = evaluate_prediction_records(
            annotations,
            results,
            mode=mode,
            provider=provider,
            model_id=model_id,
            is_mock=is_mock,
            latency_values=latency_values,
            api_requests=api_requests,
            api_calls=api_calls,
            tokens={
                "prompt_tokens": accounting.get("prompt_tokens"),
                "completion_tokens": accounting.get("completion_tokens"),
                "total_tokens": accounting.get("total_tokens"),
            },
            valid_json_rate=valid_json_rate,
            valid_schema_rate=valid_schema_rate,
            accounting=accounting,
            split=split,
        )
    return {
        "mode": mode,
        "metrics": metrics,
        "aborted_reason": payload.get("aborted_reason"),
        "run_meta": payload.get("run_meta"),
    }


def analyze_cv_anchoring(
    annotations: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    runs_by_mode: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Check whether LLM in modes C/D agrees more with CV (including unsupported CV).

    Supported/unsupported here means supported by the small manual dev annotation,
    NOT absolute truth. Agreement is not proof of correctness.
    """

    out: dict[str, Any] = {
        "note": (
            "CV findings are divided by whether the small manual dev annotation supports "
            "them. Unsupported by manual GT != proven false positive. Rates are descriptive."
        ),
        "modes": {},
    }
    images = annotations["images"]
    cv_positive_rates: dict[str, float | None] = {}
    for mode, payload in runs_by_mode.items():
        if mode not in {"B", "C", "D"}:
            continue
        by_id = {
            r["image_id"]: r
            for r in payload.get("results") or []
            if not r.get("error_kind") and r.get("analysis") is not None
        }
        stats = {
            "valid_llm_images": len(by_id),
            "cv_findings_total": 0,
            "cv_supported_total": 0,
            "cv_unsupported_total": 0,
            "agreed_with_supported_cv": 0,
            "agreed_with_unsupported_cv": 0,
            "agreement_rate_with_supported_cv": None,
            "agreement_rate_with_unsupported_cv": None,
            "llm_positive_images": 0,
            "cv_positive_and_llm_positive": 0,
            "cv_positive_images": 0,
        }
        for image_id, rec in by_id.items():
            ann = images[image_id]
            row = rows[image_id]
            cv_findings = extract_cv_findings(row)
            if cv_findings:
                stats["cv_positive_images"] += 1
            if rec.get("analysis", {}).get("damage_present") == "yes":
                stats["llm_positive_images"] += 1
            if cv_findings and rec.get("analysis", {}).get("damage_present") == "yes":
                stats["cv_positive_and_llm_positive"] += 1
            llm_damages = extract_llm_damages(rec.get("analysis"))
            for cvf in cv_findings:
                stats["cv_findings_total"] += 1
                gt_supported = False
                cv_group = cvf.get("primary_part_group") or "unknown"
                for gt in ann.get("damages") or []:
                    type_ok = _gt_damage_type_match(
                        gt.get("acceptable_damage_types") or [], cvf["label"]
                    )
                    part_ok = cv_group in set(gt.get("expected_part_groups") or [])
                    if type_ok and part_ok:
                        gt_supported = True
                        break
                if gt_supported:
                    stats["cv_supported_total"] += 1
                else:
                    stats["cv_unsupported_total"] += 1
                agreed = False
                for llmd in llm_damages:
                    tm = types_match(cvf["label"], llmd.get("damage_type"))
                    pm = parts_match(cvf.get("primary_part"), llmd.get("part_name"))
                    if tm in {"exact_type", "compatible_type"} and pm in {
                        "exact_part",
                        "unknown_part",
                    }:
                        agreed = True
                        break
                if agreed:
                    if gt_supported:
                        stats["agreed_with_supported_cv"] += 1
                    else:
                        stats["agreed_with_unsupported_cv"] += 1
        stats["agreement_rate_with_supported_cv"] = _ratio(
            stats["agreed_with_supported_cv"], stats["cv_supported_total"]
        )
        stats["agreement_rate_with_unsupported_cv"] = _ratio(
            stats["agreed_with_unsupported_cv"], stats["cv_unsupported_total"]
        )
        stats["llm_positive_rate"] = _ratio(
            stats["llm_positive_images"], max(1, stats["valid_llm_images"])
        )
        cv_positive_rates[mode] = stats["llm_positive_rate"]
        out["modes"][mode] = stats
    if "B" in out["modes"]:
        base = out["modes"]["B"]
        for mode in ("C", "D"):
            if mode in out["modes"]:
                cur = out["modes"][mode]
                r_cur = cur["agreement_rate_with_unsupported_cv"]
                r_base = base["agreement_rate_with_unsupported_cv"]
                s_cur = cur["agreement_rate_with_supported_cv"]
                s_base = base["agreement_rate_with_supported_cv"]
                out["modes"][mode]["delta_vs_B"] = {
                    "agreement_rate_unsupported_delta": (
                        round(r_cur - r_base, 4)
                        if r_cur is not None and r_base is not None
                        else None
                    ),
                    "agreement_rate_supported_delta": (
                        round(s_cur - s_base, 4)
                        if s_cur is not None and s_base is not None
                        else None
                    ),
                    "llm_positive_rate_delta": (
                        round(cur["llm_positive_rate"] - base["llm_positive_rate"], 4)
                        if cur["llm_positive_rate"] is not None
                        and base["llm_positive_rate"] is not None
                        else None
                    ),
                }
        out["anchoring_warning"] = (
            "If agreement with unsupported CV rises in C/D vs B, this is only a "
            "warning sign of anchoring, not proof; small sample and incomplete GT."
        )
    return out


__all__ = [
    "FinalAnnotationsNotReadyError",
    "analyze_cv_anchoring",
    "evaluate_mode_a",
    "evaluate_mode_e_records",
    "evaluate_prediction_records",
    "load_annotations_for_split",
    "load_dev_annotations",
    "load_json",
    "load_rows",
    "run_mode_live",
    "score_image_predictions",
    "summarize_run_payload",
    "validate_final_annotations",
    "write_json",
]
