"""Measure CPU latency and RAM overhead of strategy G vs strategy F (offline).

Loads each engine once, then repeatedly fuses the 14 cached dev14 images.
No network, no models loaded (fusion layers are pure Python over saved JSON).
"""
from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from multimodal_benchmark import load_dev_annotations, load_rows
from run_p08_offline import load_cached_analysis

RUNS = 200


def bench_engine(name: str, fuse_fn, inputs: list[tuple[dict, dict | None]]) -> dict:
    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(RUNS):
        for row, analysis in inputs:
            fuse_fn(row, analysis, provider="gemini", model_id="gemini-3.5-flash-lite", mode="B")
    wall_s = time.perf_counter() - t0
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    calls = RUNS * len(inputs)
    return {
        "engine": name,
        "runs": RUNS,
        "fusion_calls": calls,
        "wall_total_s": round(wall_s, 3),
        "ms_per_image": round(wall_s / calls * 1000.0, 3),
        "ms_per_14_image_run": round(wall_s / RUNS * 1000.0, 3),
        "tracemalloc_peak_mb": round(peak / 1024 / 1024, 4),
        "tracemalloc_current_mb": round(current / 1024 / 1024, 4),
    }


def main() -> int:
    from evidence_fusion import ENGINE_VERSION, fuse_evidence
    from gemini_first_fusion import ENGINE_VERSION_G, fuse_evidence_gemini_first

    annotations = load_dev_annotations()
    rows = load_rows()
    inputs = [
        (rows[image_id], load_cached_analysis(image_id))
        for image_id in sorted(annotations["images"])
    ]

    results = {
        "version": "p09_perf.v1",
        "dataset": "dev14",
        "runs_per_engine": RUNS,
        "no_new_api_calls": True,
        "engines": {
            "F": bench_engine(ENGINE_VERSION, fuse_evidence, inputs),
            "G": bench_engine(ENGINE_VERSION_G, fuse_evidence_gemini_first, inputs),
        },
    }
    f = results["engines"]["F"]
    g = results["engines"]["G"]
    results["g_overhead_vs_f"] = {
        "ms_per_image_delta": round(g["ms_per_image"] - f["ms_per_image"], 3),
        "ms_per_image_ratio": (
            round(g["ms_per_image"] / f["ms_per_image"], 3) if f["ms_per_image"] else None
        ),
        "tracemalloc_peak_mb_delta": round(
            g["tracemalloc_peak_mb"] - f["tracemalloc_peak_mb"], 4
        ),
    }
    out = ROOT / "eval_results_multimodal" / "p09" / "perf.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
