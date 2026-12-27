"""Measure RAM and CPU time for one fusion strategy in an isolated process."""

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
    strategy = sys.argv[1].upper()
    from io import BytesIO

    from PIL import Image

    from fusion_detector import FusionDetector, strategy_config
    from photo import inspect_photo

    rss_import = rss_mb()
    detector = FusionDetector(strategy_config(strategy))
    buf = BytesIO()
    Image.new("RGB", (640, 480), (128, 128, 128)).save(buf, format="JPEG")
    blank = buf.getvalue()
    t0 = time.perf_counter()
    detector.analyze(blank, inspect_photo(blank))
    load_s = time.perf_counter() - t0
    rss_loaded = rss_mb()

    sample = Path(__file__).resolve().parent.parent / "eval_results/images/vehide_27102020_150009image94508.jpg"
    data = sample.read_bytes()
    info = inspect_photo(data)
    c0 = time.process_time()
    t1 = time.perf_counter()
    analysis = detector.analyze(data, info)
    wall_ms = round((time.perf_counter() - t1) * 1000.0, 1)
    cpu_ms = round((time.process_time() - c0) * 1000.0, 1)
    rss_after = rss_mb()
    print(
        json.dumps(
            {
                "strategy": strategy,
                "rss_after_import_mb": rss_import,
                "rss_after_models_loaded_mb": rss_loaded,
                "rss_after_inference_mb": rss_after,
                "load_s": round(load_s, 2),
                "sample_wall_ms": wall_ms,
                "sample_cpu_ms": cpu_ms,
                "sample_calls": analysis.called_models,
                "sample_findings": len(analysis.output.findings),
            }
        )
    )


if __name__ == "__main__":
    main()
