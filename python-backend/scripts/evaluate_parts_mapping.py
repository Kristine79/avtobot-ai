"""Run car-parts segmentation and Damage-to-Part mapping over all 113 photos.

Damage detections come from the saved P0.5 Fusion strategy C outputs (recommended
default). Parts segmentation runs the real ONNX model on CPU. Strategy C carries
no CarDD damage masks, so mapping is bbox+part-mask and cannot be "confirmed";
mask-enabled examples are evaluated separately.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from damage_mapper import map_damage_to_parts, draw_damage_mapping_debug
from parts_detector import PartsDetector

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results_parts_mapping"
VIS = OUT / "vis"
_G = {}


def _init_worker():
    det = PartsDetector()
    det.warmup()
    data = _blank()
    det.analyze(data)
    _G["parts"] = det


def _blank() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (640, 480), (128, 128, 128)).save(buf, format="JPEG")
    return buf.getvalue()


def process_row(row):
    data = (ROOT / row["image_path"]).read_bytes()
    det = _G["parts"]
    t0 = time.perf_counter()
    parts_analysis = det.analyze(data)
    parts_wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    fusion_c = row.get("strategies", {}).get("C", {})
    output = fusion_c.get("output") or {}
    fused_dicts = output.get("fused") or []
    mapping = map_damage_to_parts(fused_dicts, parts_analysis.parts)

    vis = draw_damage_mapping_debug(
        data,
        parts_analysis.parts,
        mapping,
        damages=fused_dicts,
        title=f"{row['image_id']} | Fusion C + Car parts + Mapping",
    )
    (VIS / f"{row['image_id']}.jpg").write_bytes(vis)

    fusion_latency = fusion_c.get("latency_ms")
    total_latency = (
        round(fusion_latency + parts_wall_ms, 2)
        if fusion_latency is not None
        else None
    )
    return {
        "image_id": row["image_id"],
        "set": row.get("set", ""),
        "split": row.get("split", ""),
        "image_path": row["image_path"],
        "category": row.get("category", ""),
        "gt_damage_types": row.get("gt_damage_types", ""),
        "gt_presence": row.get("gt_presence", ""),
        "fusion_strategy": "C",
        "fusion_findings": len(fused_dicts),
        "fusion_latency_ms": fusion_latency,
        "parts_latency_ms": parts_wall_ms,
        "parts_preprocess_ms": round(parts_analysis.preprocess_ms, 2),
        "parts_inference_ms": round(parts_analysis.inference_ms, 2),
        "parts_postprocess_ms": round(parts_analysis.postprocess_ms, 2),
        "total_latency_ms": total_latency,
        "called_models": {
            "parts_model_calls": 1,
            "damage_models_calls": len(fusion_c.get("calls") or []),
        },
        "parts": [p.to_dict() for p in parts_analysis.parts],
        "parts_car_only": [
            p.to_dict() for p in parts_analysis.parts if p.is_car_part
        ],
        "mapping": mapping.to_dict(),
        "warnings": mapping.warnings,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    VIS.mkdir(parents=True, exist_ok=True)
    payload = json.loads(
        (ROOT / "eval_results_fusion" / "results.json").read_text(encoding="utf-8")
    )
    rows = [r for r in payload["results"] if "error" not in r]
    workers = int(os.getenv("PARTS_EVAL_WORKERS", "4"))
    results_by_id = {}
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker
    ) as pool:
        futures = {pool.submit(process_row, row): row["image_id"] for row in rows}
        done = 0
        for fut in concurrent.futures.as_completed(futures):
            image_id = futures[fut]
            try:
                rec = fut.result()
            except Exception as exc:
                rec = {"image_id": image_id, "error": f"{type(exc).__name__}:{exc}"}
            results_by_id[image_id] = rec
            done += 1
            if done % 10 == 0 or done == len(rows):
                (OUT / "results.json").write_text(
                    json.dumps(
                        {
                            "results": [results_by_id[k] for k in sorted(results_by_id)],
                            "elapsed_s": round(time.perf_counter() - t0, 1),
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                print(
                    f"{done}/{len(rows)} elapsed={time.perf_counter()-t0:.1f}s last={image_id}",
                    flush=True,
                )
    print("DONE", len(results_by_id), round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
