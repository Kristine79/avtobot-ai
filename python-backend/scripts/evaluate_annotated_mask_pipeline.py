"""Run the real full CV pipeline with mask-enabled Fusion D on the annotated subset.

Saves original images, analysis JSON and visualizations separately, and allows
P0.6 to compare bbox-only Fusion C mapping with mask-enabled Fusion D mapping.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cv_pipeline import FullCvPipelineDetector
from damage_mapper import draw_damage_mapping_debug
from fusion_detector import FusionDetector, strategy_config
from photo import inspect_photo

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results_parts_mapping"
EXAMPLES = OUT / "examples"
_G = {}


def _init_worker():
    _G["pipeline"] = FullCvPipelineDetector(
        fusion_detector=FusionDetector(strategy_config("D"))
    )


def process_one(item):
    image_id = item["image_id"]
    data = (ROOT / item["image_path"]).read_bytes()
    photo = inspect_photo(data)
    pipeline = _G["pipeline"]
    t0 = time.perf_counter()
    analysis = pipeline.analyze(data, photo)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    parts = analysis.parts_analysis.parts if analysis.parts_analysis is not None else []
    mapping = analysis.mapping_result
    mapping_dict = (
        mapping.to_dict()
        if mapping is not None
        else {"parts_available": False, "mappings": [], "warnings": [], "status_counts": {}}
    )
    fusion_fused = (
        analysis.fusion_analysis.output.fused
        if analysis.fusion_analysis is not None
        else []
    )
    vis = draw_damage_mapping_debug(
        data,
        parts,
        mapping,
        damages=fusion_fused,
        title=f"{image_id} | Fusion D (masks) + Car parts + Mapping",
    )
    (EXAMPLES / "originals").mkdir(parents=True, exist_ok=True)
    (EXAMPLES / "mapped").mkdir(parents=True, exist_ok=True)
    (EXAMPLES / "results").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / item["image_path"], EXAMPLES / "originals" / f"{image_id}.jpg")
    (EXAMPLES / "mapped" / f"{image_id}.jpg").write_bytes(vis)
    result_json = {
        "image_id": image_id,
        "image_path": item["image_path"],
        "fusion_strategy": "D",
        "called_models": (
            analysis.fusion_analysis.called_models
            if analysis.fusion_analysis is not None
            else []
        ),
        "stages": analysis.stages,
        "warnings": analysis.warnings,
        "latency_ms": analysis.latency_ms,
        "parts": [p.to_dict() for p in parts],
        "mapping": mapping_dict,
        "fusion": (
            analysis.fusion_analysis.output.to_dict()
            if analysis.fusion_analysis is not None
            else None
        ),
    }
    (EXAMPLES / "results" / f"{image_id}.json").write_text(
        json.dumps(result_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "image_id": image_id,
        "parts": [p.to_dict() for p in parts],
        "parts_car_only": [p.to_dict() for p in parts if p.is_car_part],
        "mapping": mapping_dict,
        "total_latency_ms": total_ms,
        "called_models": {"parts_model_calls": 1},
        "stages": analysis.stages,
        "warnings": analysis.warnings,
    }


def main():
    annotations = json.loads((OUT / "manual_annotations.json").read_text(encoding="utf-8"))
    fusion_payload = json.loads(
        (ROOT / "eval_results_fusion" / "results.json").read_text(encoding="utf-8")
    )
    paths = {r["image_id"]: r["image_path"] for r in fusion_payload["results"]}
    items = [
        {"image_id": image_id, "image_path": paths[image_id]}
        for image_id in annotations["images"]
        if image_id in paths
    ]
    workers = int(os.getenv("PARTS_EVAL_WORKERS", "4"))
    results_by_id = {}
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker
    ) as pool:
        futures = {pool.submit(process_one, item): item["image_id"] for item in items}
        for fut in concurrent.futures.as_completed(futures):
            image_id = futures[fut]
            try:
                rec = fut.result()
            except Exception as exc:
                rec = {"image_id": image_id, "error": f"{type(exc).__name__}:{exc}"}
            results_by_id[image_id] = rec
            print("done", image_id, flush=True)
    payload = {
        "results": [results_by_id[k] for k in sorted(results_by_id)],
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (OUT / "annotated_mask_results.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    print("DONE", len(results_by_id), round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
