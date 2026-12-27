"""Summarize P0.6 parts segmentation and damage-to-part mapping results."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results_parts_mapping"
RESULTS = OUT / "results.json"
ANNOT = OUT / "manual_annotations.json"
MASK_RESULTS = OUT / "annotated_mask_results.json"
OUT_JSON = OUT / "summary.json"
OUT_MD = OUT / "summary.md"


def latency_stats(values):
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    p95 = vals[min(len(vals) - 1, int(math.ceil(0.95 * len(vals))) - 1)]
    return {
        "n": len(vals),
        "avg_ms": round(statistics.mean(vals), 1),
        "median_ms": round(statistics.median(vals), 1),
        "p95_ms": round(p95, 1),
        "min_ms": round(min(vals), 1),
        "max_ms": round(max(vals), 1),
    }


def dataset_summary(rows):
    parts_per_image = [len(r.get("parts_car_only", [])) for r in rows]
    label_counts = Counter()
    images_without_parts = 0
    for r in rows:
        labels = [p["label"] for p in r.get("parts_car_only", [])]
        label_counts.update(labels)
        if not labels:
            images_without_parts += 1
    mappings = [m for r in rows for m in (r.get("mapping") or {}).get("mappings", [])]
    status = Counter(m["status"] for m in mappings)
    needs_review = sum(1 for m in mappings if m["needs_review"])
    damage_rows = [r for r in rows if r.get("gt_presence") == "damage"]
    clean_rows = [r for r in rows if r.get("gt_presence") == "no_damage"]
    damaged_with_any_mapping = sum(
        1 for r in damage_rows if (r.get("mapping") or {}).get("mappings")
    )
    damaged_with_probable_or_confirmed = sum(
        1
        for r in damage_rows
        if any(
            m["status"] in {"confirmed", "probable"}
            for m in (r.get("mapping") or {}).get("mappings", [])
        )
    )
    damaged_with_ambiguous = sum(
        1
        for r in damage_rows
        if any(
            m["status"] == "ambiguous"
            for m in (r.get("mapping") or {}).get("mappings", [])
        )
    )
    damaged_with_unassigned_only = sum(
        1
        for r in damage_rows
        if any(
            m["status"] == "unassigned"
            for m in (r.get("mapping") or {}).get("mappings", [])
        )
    )
    clean_with_any_finding = sum(
        1 for r in clean_rows if r.get("fusion_findings", 0) > 0
    )
    return {
        "images": len(rows),
        "parts": {
            "avg_detected_car_parts": round(statistics.mean(parts_per_image), 2)
            if parts_per_image
            else 0,
            "images_with_zero_parts": images_without_parts,
            "total_part_detections": sum(parts_per_image),
            "label_counts": dict(label_counts.most_common()),
        },
        "mapping": {
            "total_damage_mappings": len(mappings),
            "status_counts": dict(status),
            "needs_review_count": needs_review,
            "ambiguous_count": status.get("ambiguous", 0),
            "probable_count": status.get("probable", 0),
            "confirmed_count": status.get("confirmed", 0),
            "unassigned_count": status.get("unassigned", 0),
            "unavailable_count": status.get("unavailable", 0),
            "damaged_images": len(damage_rows),
            "damaged_images_with_any_mapping": damaged_with_any_mapping,
            "damaged_images_with_probable_or_confirmed": damaged_with_probable_or_confirmed,
            "damaged_images_with_ambiguous": damaged_with_ambiguous,
            "damaged_images_with_unassigned": damaged_with_unassigned_only,
            "clean_images": len(clean_rows),
            "clean_images_with_fusion_finding": clean_with_any_finding,
        },
        "latency": {
            "parts": latency_stats(r.get("parts_latency_ms") for r in rows),
            "parts_preprocess_ms": latency_stats(r.get("parts_preprocess_ms") for r in rows),
            "parts_inference_ms": latency_stats(r.get("parts_inference_ms") for r in rows),
            "parts_postprocess_ms": latency_stats(r.get("parts_postprocess_ms") for r in rows),
            "fusion_C_plus_parts": latency_stats(r.get("total_latency_ms") for r in rows),
        },
    }


def mapping_list_for_record(rec):
    if "mapping" in rec and isinstance(rec["mapping"], dict):
        return rec["mapping"].get("mappings", [])
    return rec.get("mappings", [])


def parts_list_for_record(rec):
    if "parts_car_only" in rec:
        return rec["parts_car_only"]
    return [p for p in rec.get("parts", []) if p.get("is_car_part", True)]


def manual_annotation_metrics(rows_by_id, annotations, label="mapping"):
    groups = annotations["_meta"]["label_groups"]
    img_results = []
    visible_total = visible_hit = 0
    damage_total = damage_top1_hit = damage_probable_confirmed_hit = 0
    all_statuses = Counter()
    total_extra_detections = 0
    missed_part_groups = []
    missed_damages = []

    for image_id, ann in annotations["images"].items():
        rec = rows_by_id.get(image_id)
        if rec is None or rec.get("error"):
            img_results.append({"image_id": image_id, "error": "not_evaluated"})
            continue
        parts = parts_list_for_record(rec)
        detected_labels = [p["label"] for p in parts]
        annotated_labels = set()
        part_hits = []
        part_misses = []
        for group in ann.get("visible_parts", []):
            acceptable = set(groups.get(group, [group]))
            annotated_labels.update(acceptable)
            hit = any(lbl in acceptable for lbl in detected_labels)
            visible_total += 1
            if hit:
                visible_hit += 1
                part_hits.append(group)
            else:
                part_misses.append(group)
                missed_part_groups.append(f"{image_id}:{group}")
        extra = [lbl for lbl in detected_labels if lbl not in annotated_labels]
        total_extra_detections += len(extra)

        mappings = mapping_list_for_record(rec)
        statuses = Counter(m["status"] for m in mappings)
        all_statuses.update(statuses)
        damage_hits = []
        damage_misses = []
        for dmg in ann.get("damages", []):
            acceptable = set()
            for group in dmg.get("expected_groups", []):
                acceptable.update(groups.get(group, [group]))
            damage_total += 1
            matching = [
                m for m in mappings
                if m.get("primary_part")
                and m["primary_part"]["part_label"] in acceptable
            ]
            if matching:
                damage_top1_hit += 1
                damage_hits.append(dmg["id"])
            else:
                damage_misses.append(dmg["id"])
                missed_damages.append(f"{image_id}:{dmg['id']}:{dmg['description']}")
            if any(m["status"] in {"confirmed", "probable"} for m in matching):
                damage_probable_confirmed_hit += 1

        img_results.append(
            {
                "image_id": image_id,
                "view": ann.get("view"),
                "detected_parts": detected_labels,
                "part_hits": part_hits,
                "part_misses": part_misses,
                "extra_detections_not_in_annotation": extra,
                "mapping_statuses": dict(statuses),
                "damage_hits": damage_hits,
                "damage_misses": damage_misses,
                "mapping_count": len(mappings),
                "mappings": [
                    {
                        "damage_label": m["damage_label"],
                        "status": m["status"],
                        "primary_part": None if not m.get("primary_part") else m["primary_part"]["part_label"],
                        "overlap_ratio": None if not m.get("primary_part") else m["primary_part"]["overlap_ratio"],
                        "mapping_confidence": m.get("mapping_confidence"),
                    }
                    for m in mappings
                ],
            }
        )

    return {
        "label": label,
        "annotated_images": len(annotations["images"]),
        "visible_part_groups_total": visible_total,
        "visible_part_groups_detected": visible_hit,
        "visible_part_group_recall": round(visible_hit / visible_total, 3) if visible_total else None,
        "missed_part_groups": missed_part_groups,
        "extra_detections_not_in_annotation": total_extra_detections,
        "manual_damages_total": damage_total,
        "manual_damages_primary_part_hit": damage_top1_hit,
        "manual_damage_primary_part_accuracy": round(damage_top1_hit / damage_total, 3) if damage_total else None,
        "manual_damages_probable_or_confirmed_hit": damage_probable_confirmed_hit,
        "manual_damage_probable_or_confirmed_accuracy": (
            round(damage_probable_confirmed_hit / damage_total, 3) if damage_total else None
        ),
        "missed_damages": missed_damages,
        "mapping_status_counts": dict(all_statuses),
        "images": img_results,
    }


def main():
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = [r for r in payload["results"] if "error" not in r]
    rows_by_id = {r["image_id"]: r for r in rows}
    annotations = json.loads(ANNOT.read_text(encoding="utf-8"))

    summary = {
        "dataset": dataset_summary(rows),
        "splits": {
            "existing_65": dataset_summary([r for r in rows if r.get("set") == "existing_65"]),
            "independent_48": dataset_summary([r for r in rows if r.get("set") == "independent_48"]),
        },
        "manual_annotations_fusion_C": manual_annotation_metrics(
            rows_by_id, annotations, "Fusion C (bbox-only damage)"
        ),
    }
    if MASK_RESULTS.exists():
        mask_payload = json.loads(MASK_RESULTS.read_text(encoding="utf-8"))
        mask_rows = {
            r["image_id"]: r for r in mask_payload.get("results", []) if "error" not in r
        }
        summary["manual_annotations_fusion_D_mask_enabled"] = manual_annotation_metrics(
            mask_rows, annotations, "Fusion D (CarDD masks available)"
        )
        summary["mask_enabled_pipeline"] = {
            "images": len(mask_rows),
            "latency_ms": latency_stats(r.get("total_latency_ms") for r in mask_rows.values()),
            "status_counts": dict(
                Counter(
                    m["status"]
                    for r in mask_rows.values()
                    for m in mapping_list_for_record(r)
                )
            ),
            "parts_calls": sum(r.get("called_models", {}).get("parts_model_calls", 0) for r in mask_rows.values()),
        }

    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    ds = summary["dataset"]
    lines = ["# P0.6 Parts segmentation + Damage-to-Part mapping summary\n"]
    lines.append("## Overall (113 photos, Fusion C bbox-only damage mapping)\n")
    lines.append(f"- Images: {ds['images']}")
    lines.append(f"- Avg detected car parts: {ds['parts']['avg_detected_car_parts']}")
    lines.append(f"- Images with zero parts: {ds['parts']['images_with_zero_parts']}")
    lines.append(f"- Total part detections: {ds['parts']['total_part_detections']}")
    lines.append(f"- Mapping status counts: {ds['mapping']['status_counts']}")
    lines.append(f"- Needs review: {ds['mapping']['needs_review_count']}")
    lines.append(
        f"- Damaged images with any mapping: {ds['mapping']['damaged_images_with_any_mapping']}/{ds['mapping']['damaged_images']}"
    )
    lines.append(
        f"- Damaged images with probable/confirmed mapping: {ds['mapping']['damaged_images_with_probable_or_confirmed']}/{ds['mapping']['damaged_images']}"
    )
    lines.append(f"- Parts latency: {ds['latency']['parts']}")
    lines.append(f"- Fusion C + parts latency: {ds['latency']['fusion_C_plus_parts']}")
    lines.append("\n## Splits\n")
    for name, s in summary["splits"].items():
        lines.append(
            f"- {name}: avg parts {s['parts']['avg_detected_car_parts']}, "
            f"zero-part images {s['parts']['images_with_zero_parts']}, "
            f"mapping {s['mapping']['status_counts']}"
        )
    lines.append("\n## Manual annotation subset\n")
    for key in ("manual_annotations_fusion_C", "manual_annotations_fusion_D_mask_enabled"):
        if key not in summary:
            continue
        m = summary[key]
        lines.append(f"### {m['label']}\n")
        lines.append(
            f"- Visible part group recall: {m['visible_part_groups_detected']}/{m['visible_part_groups_total']} = {m['visible_part_group_recall']}"
        )
        lines.append(f"- Missed annotated part groups: {m['missed_part_groups']}")
        lines.append(
            f"- Extra detections not in annotation (not necessarily FP): {m['extra_detections_not_in_annotation']}"
        )
        lines.append(
            f"- Manual damage primary-part hit: {m['manual_damages_primary_part_hit']}/{m['manual_damages_total']} = {m['manual_damage_primary_part_accuracy']}"
        )
        lines.append(
            f"- Manual damage probable/confirmed hit: {m['manual_damages_probable_or_confirmed_hit']}/{m['manual_damages_total']} = {m['manual_damage_probable_or_confirmed_accuracy']}"
        )
        lines.append(f"- Mapping status counts on subset: {m['mapping_status_counts']}")
        lines.append(f"- Missed damages: {m['missed_damages']}")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
