"""Evaluate fusion strategies A-F on the 65-image regression set and 48-image holdout.

Each worker loads the three real ONNX models once, runs them once per image,
then replays strategies A-F through the exact FusionDetector code path using
cached per-image model outputs. This keeps model inference cost to one pass
per image while measuring strategy-specific model call counts and latency.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image
from io import BytesIO

from detector import DetectionResult, DetectorUnavailable
from fusion_detector import FusionDetector, strategy_config
from model_registry import (
    CARDDS_SEG_INT8_CONFIG,
    DAMAGE_MODEL_FP16_CONFIG,
    DAMAGE_MODEL_INT8_CONFIG,
)
from photo import inspect_photo
from segmentation_detector import Segment, YoloSegDetector
from yolo_damage_detector import YoloDamageDetector

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results_fusion"
STRATEGIES = ["A", "B", "C", "D", "E", "F"]
MODEL_KEYS = ["yolo11_int8", "yolo11_fp16", "cardd_seg_int8"]

_G = {}


def _blank_image() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (640, 480), (128, 128, 128)).save(buf, format="JPEG")
    return buf.getvalue()


def _init_worker():
    models = {
        "yolo11_int8": YoloDamageDetector(DAMAGE_MODEL_INT8_CONFIG),
        "yolo11_fp16": YoloDamageDetector(DAMAGE_MODEL_FP16_CONFIG),
        "cardd_seg_int8": YoloSegDetector(CARDDS_SEG_INT8_CONFIG),
    }
    # Warm up once per worker so timings are not dominated by graph init.
    data = _blank_image()
    info = inspect_photo(data)
    for key, model in models.items():
        if key == "cardd_seg_int8":
            model.analyze(data)
        else:
            model.detect(info, data)
    _G["models"] = models


class _CachedDetectModel:
    def __init__(self, config, findings=None, error=None):
        self.config = config
        self._findings = findings or []
        self._error = error

    def detect(self, photo, image_bytes):
        if self._error:
            raise DetectorUnavailable(self._error)
        return DetectionResult(status="ok", findings=list(self._findings))


class _CachedSegModel:
    def __init__(self, config, segments=None, error=None):
        self.config = config
        self._segments = segments or []
        self._error = error

    def analyze(self, image_bytes):
        if self._error:
            raise DetectorUnavailable(self._error)
        return SimpleNamespace(segments=list(self._segments))


def _run_model_real(key, data, info):
    model = _G["models"][key]
    t0 = time.perf_counter()
    c0 = time.process_time()
    try:
        if key == "cardd_seg_int8":
            analysis = model.analyze(data)
            segments = analysis.segments
            findings = [s.finding for s in segments]
        else:
            segments = []
            result = model.detect(info, data)
            findings = list(result.findings or [])
        return {
            "status": "ok",
            "findings": findings,
            "segments": segments,
            "timing_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cpu_ms": round((time.process_time() - c0) * 1000.0, 2),
        }
    except Exception as exc:
        return {
            "status": "error",
            "error": f"{type(exc).__name__}:{exc}",
            "findings": [],
            "segments": [],
            "timing_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cpu_ms": round((time.process_time() - c0) * 1000.0, 2),
        }


def process_image(item):
    path = ROOT / item["image_path"]
    data = path.read_bytes()
    info = inspect_photo(data)
    raw = {}
    for key in MODEL_KEYS:
        raw[key] = _run_model_real(key, data, info)

    # Cached model facades used to replay each strategy through FusionDetector.
    configured = {
        "yolo11_int8": (
            _CachedDetectModel(
                DAMAGE_MODEL_INT8_CONFIG,
                raw["yolo11_int8"]["findings"],
                raw["yolo11_int8"].get("error"),
            )
            if raw["yolo11_int8"]["status"] == "ok"
            else _CachedDetectModel(
                DAMAGE_MODEL_INT8_CONFIG, error=raw["yolo11_int8"].get("error")
            )
        ),
        "yolo11_fp16": (
            _CachedDetectModel(
                DAMAGE_MODEL_FP16_CONFIG,
                raw["yolo11_fp16"]["findings"],
                raw["yolo11_fp16"].get("error"),
            )
            if raw["yolo11_fp16"]["status"] == "ok"
            else _CachedDetectModel(
                DAMAGE_MODEL_FP16_CONFIG, error=raw["yolo11_fp16"].get("error")
            )
        ),
        "cardd_seg_int8": (
            _CachedSegModel(
                CARDDS_SEG_INT8_CONFIG,
                raw["cardd_seg_int8"]["segments"],
                raw["cardd_seg_int8"].get("error"),
            )
            if raw["cardd_seg_int8"]["status"] == "ok"
            else _CachedSegModel(
                CARDDS_SEG_INT8_CONFIG, error=raw["cardd_seg_int8"].get("error")
            )
        ),
    }

    strategies = {}
    for key in STRATEGIES:
        cfg = strategy_config(key)
        detector = FusionDetector(cfg, models=configured)
        try:
            analysis = detector.analyze(data, info)
            calls = list(analysis.called_models)
            latency = sum(raw[m]["timing_ms"] for m in calls if raw[m]["status"] == "ok")
            cpu = sum(raw[m]["cpu_ms"] for m in calls if raw[m]["status"] == "ok")
            strategies[key] = {
                "status": "ok",
                "output": analysis.output.to_dict(),
                "findings": [f.model_dump() for f in analysis.output.findings],
                "calls": calls,
                "latency_ms": round(latency, 2),
                "cpu_ms": round(cpu, 2),
                "used_fallback": analysis.used_fallback,
            }
        except DetectorUnavailable as exc:
            strategies[key] = {
                "status": "detector_unavailable",
                "error": str(exc),
                "output": None,
                "findings": [],
                "calls": list(analysis.called_models) if "analysis" in locals() else [],
            }

    return {
        "image_id": item["image_id"],
        "set": item.get("set", ""),
        "split": item.get("split", ""),
        "image_path": item["image_path"],
        "source": item.get("source", ""),
        "category": item.get("category", ""),
        "gt_damage_types": item.get("gt_damage_types", ""),
        "gt_presence": item.get("gt_presence", ""),
        "gt_reliability": item.get("gt_reliability", ""),
        "gt_boxes_yolo": item.get("gt_boxes_yolo", ""),
        "independence": item.get("independence", ""),
        "photo": {
            "width": info.width,
            "height": info.height,
            "format": info.format,
            "bytes": len(data),
        },
        "raw": {
            key: {
                "status": raw[key]["status"],
                "error": raw[key].get("error"),
                "timing_ms": raw[key]["timing_ms"],
                "cpu_ms": raw[key]["cpu_ms"],
                "finding_count": len(raw[key]["findings"]),
                "findings": [f.model_dump() for f in raw[key]["findings"]],
            }
            for key in MODEL_KEYS
        },
        "strategies": strategies,
    }


def build_manifest() -> list[dict]:
    items = []
    compare = json.loads(
        (ROOT / "eval_results_compare" / "results.json").read_text(encoding="utf-8")
    )
    for row in compare["results"]:
        image_id = row["image_id"]
        split = "test65" if int(hashlib.sha256(image_id.encode()).hexdigest()[:8], 16) % 3 == 0 else "dev65"
        items.append(
            {
                "image_id": image_id,
                "set": "existing_65",
                "split": split,
                "image_path": row["image_path"],
                "source": row.get("source", ""),
                "category": row.get("category", ""),
                "gt_damage_types": row.get("gt_damage_types", ""),
                "gt_presence": row.get("gt_presence", ""),
                "gt_reliability": row.get("gt_reliability", ""),
                "gt_boxes_yolo": row.get("gt_boxes_yolo", ""),
                "independence": row.get("independence", ""),
            }
        )
    independent = json.loads(
        (ROOT / "eval_results_independent" / "manifest.json").read_text(encoding="utf-8")
    )
    for row in independent:
        item = dict(row)
        item["set"] = "independent_48"
        item["split"] = "independent48"
        items.append(item)
    return items


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    print("IMAGES", len(manifest), flush=True)
    workers = int(os.getenv("FUSION_EVAL_WORKERS", "4"))
    results_by_id = {}
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker
    ) as pool:
        futures = {pool.submit(process_image, item): item["image_id"] for item in manifest}
        done = 0
        for fut in concurrent.futures.as_completed(futures):
            image_id = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:
                row = {"image_id": image_id, "error": f"{type(exc).__name__}:{exc}"}
            results_by_id[image_id] = row
            done += 1
            if done % 5 == 0 or done == len(manifest):
                payload = {
                    "manifest": manifest,
                    "results": [results_by_id[k] for k in sorted(results_by_id)],
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                }
                (OUT / "results.json").write_text(
                    json.dumps(payload, ensure_ascii=False), encoding="utf-8"
                )
                print(
                    f"{done}/{len(manifest)} elapsed={time.perf_counter()-t0:.1f}s last={image_id}",
                    flush=True,
                )
    print("DONE", len(results_by_id), round(time.perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
