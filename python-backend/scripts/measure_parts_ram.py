"""Measure RAM/CPU for parts detector and full CV pipeline (P0.6)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def rss_mb() -> float:
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {os.getpid()}).WorkingSet64"],
        text=True,
    ).strip()
    return round(int(out) / 1024 / 1024, 1)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "parts"
    from io import BytesIO

    from PIL import Image

    from photo import inspect_photo

    rss_import = rss_mb()
    if mode == "parts":
        from parts_detector import PartsDetector

        obj = PartsDetector()
        analyze = lambda data: obj.analyze(data)  # noqa: E731
    elif mode == "pipeline":
        from cv_pipeline import FullCvPipelineDetector

        obj = FullCvPipelineDetector()
        analyze = lambda data: obj.analyze(data, inspect_photo(data))  # noqa: E731
    else:
        raise SystemExit("unknown mode")

    buf = BytesIO()
    Image.new("RGB", (640, 480), (128, 128, 128)).save(buf, format="JPEG")
    blank = buf.getvalue()
    t0 = time.perf_counter()
    analyze(blank)
    load_s = time.perf_counter() - t0
    rss_loaded = rss_mb()

    sample = Path(__file__).resolve().parent.parent / "eval_results_new/images/drbimmer_F_Normal_FN_101.jpg"
    data = sample.read_bytes()
    c0 = time.process_time()
    t1 = time.perf_counter()
    result = analyze(data)
    wall_ms = round((time.perf_counter() - t1) * 1000.0, 1)
    cpu_ms = round((time.process_time() - c0) * 1000.0, 1)
    rss_after = rss_mb()
    if mode == "parts":
        parts_n = len(result.parts)
        mappings_n = None
    else:
        parts_n = len(result.parts_analysis.parts) if result.parts_analysis else None
        mappings_n = len(result.mapping_result.mappings) if result.mapping_result else None
    print(
        json.dumps(
            {
                "mode": mode,
                "rss_after_import_mb": rss_import,
                "rss_after_models_loaded_mb": rss_loaded,
                "rss_after_inference_mb": rss_after,
                "load_s": round(load_s, 2),
                "sample_wall_ms": wall_ms,
                "sample_cpu_ms": cpu_ms,
                "sample_parts": parts_n,
                "sample_mappings": mappings_n,
            }
        )
    )


if __name__ == "__main__":
    main()
