"""Aggregate fusion strategy evaluation results into metrics and markdown tables."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "eval_results_fusion" / "results.json"
OUT_JSON = ROOT / "eval_results_fusion" / "summary.json"
OUT_MD = ROOT / "eval_results_fusion" / "summary.md"

STRATEGIES = ["A", "B", "C", "D", "E", "F"]
MODELS = ["yolo11_int8", "yolo11_fp16", "cardd_seg_int8"]
LABELS = ["dent", "scratch", "crack", "glass_shatter", "lamp_broken", "tire_flat"]
FINE_LABELS = set(LABELS)
SPLITS = ["dev65", "test65", "independent48", "all65", "all113"]


def parse_types(raw: str) -> set[str]:
    return {x.strip() for x in (raw or "").split("|") if x.strip()}


def pct(n: int, d: int):
    return round(100.0 * n / d, 1) if d else None


def box_iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def parse_gt_boxes(row: dict) -> list[dict]:
    raw = row.get("gt_boxes_yolo") or ""
    if not raw.strip():
        return []
    try:
        items = json.loads(raw)
    except Exception:
        return []
    w = row["photo"]["width"]
    h = row["photo"]["height"]
    out = []
    for item in items:
        if not isinstance(item, list) or len(item) < 5:
            continue
        label, cx, cy, bw, bh = item[0], float(item[1]), float(item[2]), float(item[3]), float(item[4])
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        out.append({"label": label, "bbox": [x1, y1, x2, y2]})
    return out


def rows_for_split(rows: list[dict], split: str) -> list[dict]:
    if split == "all65":
        return [r for r in rows if r.get("set") == "existing_65"]
    if split == "all113":
        return list(rows)
    return [r for r in rows if r.get("split") == split]


def image_metrics(rows, strategy, accepted_only=False):
    tp = fp = tn = fn = 0
    fp_ids = []
    fn_ids = []
    for row in rows:
        rec = row.get("strategies", {}).get(strategy)
        if not rec or rec.get("status") != "ok":
            continue
        output = rec.get("output") or {}
        fused = output.get("fused") or []
        if accepted_only:
            positive = any(item.get("status") == "accepted" for item in fused)
        else:
            positive = len(rec.get("findings") or []) > 0
        gt_positive = row.get("gt_presence") == "damage"
        if gt_positive and positive:
            tp += 1
        elif gt_positive and not positive:
            fn += 1
            fn_ids.append(row["image_id"])
        elif not gt_positive and positive:
            fp += 1
            fp_ids.append(row["image_id"])
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else None
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "damage_n": tp + fn, "clean_n": fp + tn,
        "precision": None if precision is None else round(precision, 3),
        "recall": None if recall is None else round(recall, 3),
        "f1": None if f1 is None else round(f1, 3),
        "false_positive_rate": round(fp / (fp + tn), 3) if (fp + tn) else None,
        "false_positive_ids": sorted(fp_ids),
        "missed_damage_ids": sorted(fn_ids),
    }


def box_metrics(rows, strategy):
    """Class-aware greedy box matching at IoU >= 0.5 on rows with GT boxes."""
    per_class = {label: {"gt": 0, "pred": 0, "tp": 0} for label in LABELS}
    total_gt = total_pred = total_tp = 0
    loc_tp = loc_pred = 0  # class-agnostic localization (label ignored)
    matched_ious = []
    used_rows = 0
    for row in rows:
        rec = row.get("strategies", {}).get(strategy)
        if not rec or rec.get("status") != "ok":
            continue
        gt_boxes = parse_gt_boxes(row)
        if not gt_boxes:
            continue
        used_rows += 1
        preds = [
            {"label": f["label"], "bbox": f["bbox_xyxy"]}
            for f in (rec.get("findings") or [])
        ]
        for label in LABELS:
            gts = [g for g in gt_boxes if g["label"] == label]
            ps = [p for p in preds if p["label"] == label]
            per_class[label]["gt"] += len(gts)
            per_class[label]["pred"] += len(ps)
            total_gt += len(gts)
            total_pred += len(ps)
            used_p = set()
            for g in gts:
                best_i = -1
                best_iou = 0.0
                for pi, p in enumerate(ps):
                    if pi in used_p:
                        continue
                    iou = box_iou(g["bbox"], p["bbox"])
                    if iou > best_iou:
                        best_iou, best_i = iou, pi
                if best_iou >= 0.5 and best_i >= 0:
                    used_p.add(best_i)
                    per_class[label]["tp"] += 1
                    total_tp += 1
                    matched_ious.append(best_iou)

        # Class-agnostic localization: each GT box matched by any predicted box.
        loc_pred += len(preds)
        used_p = set()
        for g in gt_boxes:
            best_iou = 0.0
            best_i = -1
            for pi, p in enumerate(preds):
                if pi in used_p:
                    continue
                iou = box_iou(g["bbox"], p["bbox"])
                if iou > best_iou:
                    best_iou, best_i = iou, pi
            if best_iou >= 0.5 and best_i >= 0:
                used_p.add(best_i)
                loc_tp += 1

    def prf(tp, pred, gt):
        p = tp / pred if pred else None
        r = tp / gt if gt else None
        f1 = (2 * p * r / (p + r)) if p and r else None
        return (
            None if p is None else round(p, 3),
            None if r is None else round(r, 3),
            None if f1 is None else round(f1, 3),
        )

    classes = {}
    for label, c in per_class.items():
        p, r, f1 = prf(c["tp"], c["pred"], c["gt"])
        classes[label] = {
            "gt": c["gt"], "pred": c["pred"], "tp": c["tp"],
            "precision": p, "recall": r, "f1": f1,
        }
    p, r, f1 = prf(total_tp, total_pred, total_gt)
    lp, lr, lf1 = prf(loc_tp, loc_pred, total_gt)
    return {
        "rows_with_gt_boxes": used_rows,
        "gt_boxes": total_gt,
        "pred_boxes": total_pred,
        "tp_boxes": total_tp,
        "precision_at_iou50": p,
        "recall_at_iou50": r,
        "f1_at_iou50": f1,
        "localization_class_agnostic": {
            "precision": lp, "recall": lr, "f1": lf1,
        },
        "mean_matched_iou": round(statistics.mean(matched_ious), 3) if matched_ious else None,
        "per_class": classes,
    }


def class_recall_image_level(rows, strategy):
    present = Counter()
    hits = Counter()
    for row in rows:
        gt = parse_types(row.get("gt_damage_types", ""))
        if not gt or not gt.issubset(FINE_LABELS):
            continue
        rec = row.get("strategies", {}).get(strategy)
        if not rec or rec.get("status") != "ok":
            continue
        preds = {f["label"] for f in (rec.get("findings") or [])}
        for label in gt:
            present[label] += 1
            if label in preds:
                hits[label] += 1
    return {
        label: {
            "support": present[label],
            "detected": hits[label],
            "recall": round(hits[label] / present[label], 3) if present[label] else None,
        }
        for label in LABELS
    }


def latency_metrics(rows, strategy):
    lat = []
    cpu = []
    calls = Counter()
    called_by_images = Counter()
    for row in rows:
        rec = row.get("strategies", {}).get(strategy)
        if not rec or rec.get("status") != "ok":
            continue
        lat.append(rec["latency_ms"])
        cpu.append(rec.get("cpu_ms", 0.0))
        for model in rec.get("calls") or []:
            calls[model] += 1
        for model in set(rec.get("calls") or []):
            called_by_images[model] += 1
    if not lat:
        return None
    ordered = sorted(lat)
    p95 = ordered[min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1)]
    n = len(lat)
    return {
        "images": n,
        "avg_ms": round(statistics.mean(lat), 1),
        "median_ms": round(statistics.median(lat), 1),
        "p95_ms": round(p95, 1),
        "min_ms": round(min(lat), 1),
        "max_ms": round(max(lat), 1),
        "avg_cpu_ms": round(statistics.mean(cpu), 1),
        "calls_total": dict(calls),
        "calls_avg_per_image": {
            m: round(calls[m] / n, 3) for m in MODELS
        },
        "call_rate": {
            m: round(called_by_images[m] / n, 3) for m in MODELS
        },
        "total_calls": sum(calls.values()),
    }


def clean_fp_labels(rows, strategy):
    counts = Counter()
    for row in rows:
        if row.get("gt_presence") != "no_damage":
            continue
        rec = row.get("strategies", {}).get(strategy)
        if not rec or rec.get("status") != "ok":
            continue
        for f in rec.get("findings") or []:
            counts[f["label"]] += 1
    return dict(sorted(counts.items()))


def spatial_and_support(rows, strategy):
    basis = Counter()
    support = Counter()
    fused_n = 0
    merged_models = 0
    for row in rows:
        rec = row.get("strategies", {}).get(strategy)
        if not rec or rec.get("status") != "ok":
            continue
        for item in (rec.get("output") or {}).get("fused") or []:
            fused_n += 1
            support[str(item.get("support_count", 0))] += 1
            if item.get("support_count", 0) >= 2:
                merged_models += 1
            for reason in item.get("reasons", []):
                if reason.startswith("spatial_basis:"):
                    basis[reason.split(":", 1)[1]] += 1
    return {
        "fused_total": fused_n,
        "multi_model_confirmed": merged_models,
        "support_distribution": dict(sorted(support.items())),
        "spatial_basis_counts": dict(sorted(basis.items())),
    }


def complementarity(rows):
    """Which raw model detects each GT fine class on the regression set."""
    result = {}
    for label in LABELS:
        support = 0
        per_model = Counter()
        union = 0
        unique_only = Counter()
        overlaps = Counter()
        for row in rows:
            gt = parse_types(row.get("gt_damage_types", ""))
            if label not in gt or not gt.issubset(FINE_LABELS):
                continue
            support += 1
            raw = row.get("raw", {})
            models_hit = []
            for model in MODELS:
                labels = {
                    f["label"] for f in raw.get(model, {}).get("findings", [])
                }
                if label in labels:
                    models_hit.append(model)
            for m in models_hit:
                per_model[m] += 1
            if models_hit:
                union += 1
            if len(models_hit) == 1:
                unique_only[models_hit[0]] += 1
            overlaps["+".join(models_hit) if models_hit else "none"] += 1
        result[label] = {
            "support_images": support,
            "model_detected": {m: per_model[m] for m in MODELS},
            "model_recall": {
                m: round(per_model[m] / support, 3) if support else None for m in MODELS
            },
            "union_detected": union,
            "union_recall": round(union / support, 3) if support else None,
            "unique_only": {m: unique_only[m] for m in MODELS},
            "hit_patterns": dict(sorted(overlaps.items())),
        }
    return result


def main():
    payload = json.loads(IN.read_text(encoding="utf-8"))
    rows = [r for r in payload["results"] if "error" not in r]
    summary = {
        "dataset_counts": {
            split: {
                "images": len(rows_for_split(rows, split)),
                "damage": sum(1 for r in rows_for_split(rows, split) if r.get("gt_presence") == "damage"),
                "clean": sum(1 for r in rows_for_split(rows, split) if r.get("gt_presence") == "no_damage"),
            }
            for split in SPLITS
        },
        "strategies": {},
        "complementarity_65": complementarity([r for r in rows if r.get("set") == "existing_65"]),
    }
    for strategy in STRATEGIES:
        s = {}
        for split in SPLITS:
            split_rows = rows_for_split(rows, split)
            s[split] = {
                "image_level": image_metrics(split_rows, strategy),
                "image_level_accepted_only": image_metrics(split_rows, strategy, accepted_only=True),
                "box_iou50": box_metrics(split_rows, strategy),
                "class_recall_image_level": class_recall_image_level(split_rows, strategy),
                "latency": latency_metrics(split_rows, strategy),
                "clean_false_positive_labels": clean_fp_labels(split_rows, strategy),
                "spatial_and_support": spatial_and_support(split_rows, strategy),
            }
        summary["strategies"][strategy] = s

    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = []
    lines.append("# Fusion strategy summary\n")
    lines.append("## Image-level metrics\n")
    lines.append("| Strategy | Split | Precision | Recall | F1 | FPR | TP/FP/TN/FN | Ambiguous |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for strategy in STRATEGIES:
        for split in ["dev65", "test65", "independent48", "all65", "all113"]:
            m = summary["strategies"][strategy][split]["image_level"]
            amb = sum(
                1 for r in rows_for_split(rows, split)
                if (r.get("strategies", {}).get(strategy, {}).get("output") or {}).get("fused")
                for item in r["strategies"][strategy]["output"]["fused"]
                if item.get("status") == "ambiguous"
            )
            lines.append(
                f"| {strategy} | {split} | {m['precision']} | {m['recall']} | {m['f1']} | "
                f"{m['false_positive_rate']} | {m['tp']}/{m['fp']}/{m['tn']}/{m['fn']} | {amb} |"
            )
    lines.append("\n## Box localization IoU>=0.5 (class-aware)\n")
    lines.append("| Strategy | Split | Precision | Recall | F1 | mean IoU | GT boxes | Pred boxes |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for strategy in STRATEGIES:
        for split in ["dev65", "test65", "independent48", "all65"]:
            m = summary["strategies"][strategy][split]["box_iou50"]
            lines.append(
                f"| {strategy} | {split} | {m['precision_at_iou50']} | {m['recall_at_iou50']} | "
                f"{m['f1_at_iou50']} | {m['mean_matched_iou']} | {m['gt_boxes']} | {m['pred_boxes']} |"
            )
    lines.append("\n## Latency and model calls (independent48)\n")
    lines.append("| Strategy | avg ms | median ms | p95 ms | avg CPU ms | calls avg INT8/FP16/CarDD |")
    lines.append("|---|---|---|---|---|---|")
    for strategy in STRATEGIES:
        m = summary["strategies"][strategy]["independent48"]["latency"]
        c = m["calls_avg_per_image"]
        lines.append(
            f"| {strategy} | {m['avg_ms']} | {m['median_ms']} | {m['p95_ms']} | {m['avg_cpu_ms']} | "
            f"{c['yolo11_int8']}/{c['yolo11_fp16']}/{c['cardd_seg_int8']} |"
        )
    lines.append("\n## Per-class image-level recall (all65 fine GT)\n")
    lines.append("| Strategy | " + " | ".join(LABELS) + " |")
    lines.append("|---" * (len(LABELS) + 1) + "|")
    for strategy in STRATEGIES:
        cr = summary["strategies"][strategy]["all65"]["class_recall_image_level"]
        lines.append(
            f"| {strategy} | "
            + " | ".join(
                f"{cr[l]['detected']}/{cr[l]['support']} ({cr[l]['recall']})"
                for l in LABELS
            )
            + " |"
        )
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT_JSON, OUT_MD)


if __name__ == "__main__":
    main()
