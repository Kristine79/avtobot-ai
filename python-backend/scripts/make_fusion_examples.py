"""Render explainability examples (successes and errors) for strategy D."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fusion_detector import FusionDetector, draw_fusion_debug, strategy_config
from photo import inspect_photo

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results_fusion" / "examples"
DATA = ROOT / "eval_results_fusion" / "results.json"


def _fused(rec):
    return ((rec or {}).get("output") or {}).get("fused") or []


def pick_examples(rows):
    picks = {}

    # 1. Successful multi-model confirmed damage matching the GT class.
    for row in rows:
        rec = row.get("strategies", {}).get("D", {})
        if row.get("gt_presence") != "damage":
            continue
        gt = {x.strip() for x in (row.get("gt_damage_types") or "").split("|") if x.strip()}
        fused = _fused(rec)
        multi = [
            f for f in fused
            if f.get("support_count", 0) >= 2
            and f.get("status") == "accepted"
            and (not gt or f.get("label") in gt)
        ]
        if multi:
            multi.sort(key=lambda f: -f.get("confidence", 0))
            picks["success_confirmed_damage"] = {
                "row": row,
                "note": (
                    f"{multi[0]['label']} confirmed by {multi[0]['supporting_models']} "
                    f"(GT={row.get('gt_damage_types')})"
                ),
            }
            break

    # 2. Successful clean image with no findings (not proof, but true negative here).
    for row in rows:
        rec = row.get("strategies", {}).get("D", {})
        if row.get("gt_presence") == "no_damage" and rec.get("status") == "ok" and not (rec.get("findings") or []):
            picks["success_clean_no_findings"] = {
                "row": row,
                "note": "no findings; warning says absence is not proof",
            }
            break

    # 3. False positive on an undamaged car.
    for row in rows:
        if row.get("gt_presence") != "no_damage":
            continue
        rec = row.get("strategies", {}).get("D", {})
        fused = _fused(rec)
        if fused:
            picks["error_false_positive_clean"] = {
                "row": row,
                "note": "false positive finding(s): " + ", ".join(
                    f"{f['label']}({f['confidence']:.2f})" for f in fused
                ),
            }
            break

    # 4. Missed damage.
    for row in rows:
        if row.get("gt_presence") != "damage":
            continue
        rec = row.get("strategies", {}).get("D", {})
        if rec.get("status") == "ok" and not (rec.get("findings") or []):
            picks["error_missed_damage"] = {
                "row": row,
                "note": f"GT={row.get('gt_damage_types')} but no finding",
            }
            break

    # 5. Ambiguous / disputed detection for manual review.
    for row in rows:
        fused = _fused(row.get("strategies", {}).get("D", {}))
        ambiguous = [f for f in fused if f.get("status") == "ambiguous"]
        if not ambiguous:
            continue
        close = [
            f for f in ambiguous
            if any("close_class_conflict" in r for r in f.get("reasons", []))
        ]
        if close:
            picks["review_ambiguous_class_conflict"] = {
                "row": row,
                "note": "; ".join(close[0].get("reasons", [])),
            }
            break
    if "review_ambiguous_class_conflict" not in picks:
        for row in rows:
            fused = _fused(row.get("strategies", {}).get("D", {}))
            ambiguous = [f for f in fused if f.get("status") == "ambiguous"]
            if ambiguous:
                picks["review_ambiguous_single_model"] = {
                    "row": row,
                    "note": "; ".join(ambiguous[0].get("reasons", [])),
                }
                break

    # 6. Broken-lamp error / class-specific example if present.
    for row in rows:
        if row.get("gt_presence") != "no_damage":
            continue
        rec = row.get("strategies", {}).get("A", {})
        labels = [f["label"] for f in (rec.get("findings") or [])]
        if "lamp_broken" in labels:
            picks["error_lamp_false_positive"] = {
                "row": row,
                "note": "baseline INT8 predicted lamp_broken on clean car",
            }
            break
    return picks


def main():
    payload = json.loads(DATA.read_text(encoding="utf-8"))
    rows = [r for r in payload["results"] if "error" not in r]
    picks = pick_examples(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    detector = FusionDetector(strategy_config("D"))
    for case, info in picks.items():
        row = info["row"]
        image_id = row["image_id"]
        data = (ROOT / row["image_path"]).read_bytes()
        photo = inspect_photo(data)
        analysis = detector.analyze(data, photo)
        title = (
            f"Case {case} | {image_id} | GT={row.get('gt_presence')} "
            f"({row.get('gt_damage_types') or 'none'}) | {info['note']}"
        )
        vis = draw_fusion_debug(data, analysis.output, title=title)
        (OUT / f"{case}_{image_id}.jpg").write_bytes(vis)
        (OUT / f"{case}_{image_id}.json").write_text(
            json.dumps(
                {
                    "case": case,
                    "note": info["note"],
                    "image_id": image_id,
                    "set": row.get("set"),
                    "split": row.get("split"),
                    "gt_presence": row.get("gt_presence"),
                    "gt_damage_types": row.get("gt_damage_types"),
                    "output": analysis.output.to_dict(),
                    "calls": analysis.called_models,
                    "model_timings_ms": analysis.model_timings_ms,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        manifest[case] = {
            "image_id": image_id,
            "image_file": f"{case}_{image_id}.jpg",
            "meta_file": f"{case}_{image_id}.json",
            "note": info["note"],
        }
        print("saved", case, image_id, flush=True)
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
