"""Run isolated RAM/CPU measurements for strategies A-F and save JSON."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    results = []
    for strategy in ["A", "B", "C", "D", "E", "F"]:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/measure_fusion_ram.py"), strategy],
            capture_output=True,
            text=True,
            check=True,
        )
        line = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
        rec = json.loads(line)
        results.append(rec)
        print(json.dumps(rec), flush=True)
    (ROOT / "eval_results_fusion" / "ram.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
