"""Offline demo evidence matcher (P1.0).

Demo mode never fabricates an "AI analysis". It only reuses *existing local
evidence* (saved P0.6 CV rows + cached P0.7.1 Gemini mode B responses) when
the uploaded image is byte-identical (SHA256) to a known local evaluation
image, and the fusion itself is re-run locally and deterministically on that
evidence. Manual ground-truth annotations are never read here.

If no cached evidence matches the image hash, demo mode honestly reports
``demo_no_cached_evidence`` instead of inventing a result.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CV_ROWS_PATH = ROOT / "eval_results_parts_mapping" / "results.json"
LLM_CACHE_DIR = (
    ROOT
    / "eval_results_multimodal"
    / "p071_live"
    / "cache"
    / "gemini-3.5-flash-lite"
    / "B"
)

DEMO_SOURCE = "sha256_match:p06_cv_row+p071_gemini_mode_b_cache"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class DemoEvidenceIndex:
    """Lazy-built index: image SHA256 -> (cv_row, cached_llm_analysis)."""

    def __init__(self) -> None:
        self._by_hash: dict[str, dict[str, Any]] | None = None
        self._lock = threading.Lock()

    def _build(self) -> dict[str, dict[str, Any]]:
        index: dict[str, dict[str, Any]] = {}
        if not CV_ROWS_PATH.is_file() or not LLM_CACHE_DIR.is_dir():
            return index
        try:
            rows_payload = json.loads(CV_ROWS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return index
        root_resolved = ROOT.resolve()
        for row in rows_payload.get("results", []):
            if not isinstance(row, dict) or "error" in row:
                continue
            image_id = row.get("image_id")
            rel = row.get("image_path")
            if not image_id or not rel:
                continue
            img_path = (ROOT / rel).resolve()
            try:
                img_path.relative_to(root_resolved)
            except ValueError:
                continue
            if not img_path.is_file():
                continue
            cache_files = sorted(LLM_CACHE_DIR.glob(f"{image_id}__*.json"))
            if not cache_files:
                continue
            try:
                cache_rec = json.loads(cache_files[0].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not cache_rec.get("ok") or not isinstance(cache_rec.get("parsed"), dict):
                continue
            try:
                digest = _sha256(img_path.read_bytes())
            except OSError:
                continue
            index[digest] = {
                "cv_row": row,
                "llm_analysis": cache_rec["parsed"],
                "source": DEMO_SOURCE,
            }
        return index

    def lookup(self, image_bytes: bytes) -> dict[str, Any] | None:
        if self._by_hash is None:
            with self._lock:
                if self._by_hash is None:
                    self._by_hash = self._build()
        return self._by_hash.get(_sha256(image_bytes))


_INDEX = DemoEvidenceIndex()


def find_demo_evidence(image_bytes: bytes) -> dict[str, Any] | None:
    return _INDEX.lookup(image_bytes)


__all__ = ["DEMO_SOURCE", "DemoEvidenceIndex", "find_demo_evidence"]
