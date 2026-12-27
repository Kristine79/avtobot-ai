"""Detector abstraction for AvtoBot AI.

This module intentionally separates "runtime is ready" from "damage model is
configured". No detector may fabricate findings or repair costs.
"""

from __future__ import annotations

import hashlib
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from schemas import Finding, ModelInfo, PhotoInfo


class DetectorUnavailable(RuntimeError):
    """Raised when inference cannot be performed honestly."""


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a single ONNX model artifact."""

    model_id: str
    version: str
    sha256: str
    input_name: str
    input_shape: list[int]
    input_dtype: str = "float32"
    labels: list[str] = field(default_factory=list)
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    model_path: Path = Path("")
    # Explicit marker: fixture models prove runtime execution only.
    purpose: str = "unconfigured"  # unconfigured | fixture | damage_detection

    @property
    def is_present(self) -> bool:
        return self.model_path.is_file()

    @property
    def is_damage_model(self) -> bool:
        return self.purpose == "damage_detection"


@dataclass(frozen=True)
class DetectionResult:
    status: str
    findings: list[Finding] | None = None
    repair_cost: None = None
    warnings: list[str] = field(default_factory=list)
    model: ModelInfo | None = None
    # P0.6 optional pipeline extensions; legacy modes leave these None.
    parts: list[Any] | None = None
    damage_part_mappings: list[Any] | None = None
    stages: list[str] | None = None


class Detector(Protocol):
    name: str

    def detect(self, photo: PhotoInfo, image_bytes: bytes) -> DetectionResult:
        """Return an honest assessment result. Never fabricate findings/costs."""


class NoopDetector:
    """Placeholder used until a real, evaluated damage model is configured."""

    name = "not_configured"

    def detect(self, photo: PhotoInfo, image_bytes: bytes) -> DetectionResult:
        return DetectionResult(
            status="detector_unavailable",
            findings=None,
            repair_cost=None,
            warnings=["no_cv_model_connected"],
            model=None,
        )


def _resolve_threads() -> tuple[int, int]:
    # Conservative defaults for small serverless CPU environments.
    intra = int(os.getenv("ONNX_INTRA_OP_THREADS", "1"))
    inter = int(os.getenv("ONNX_INTER_OP_THREADS", "1"))
    return max(1, intra), max(1, inter)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class OnnxDetector:
    """Minimal ONNX Runtime base with lazy init and safe defaults.

    It can execute a configured ONNX graph. It does NOT claim damage detection
    unless a real damage model is explicitly configured and a postprocess is
    implemented by a specialized subclass.
    """

    name = "onnx"

    def __init__(
        self,
        config: ModelConfig,
        *,
        max_concurrent_runs: int | None = None,
    ) -> None:
        self.config = config
        self._session: Any = None
        self._init_lock = threading.Lock()
        limit = max_concurrent_runs or int(os.getenv("ONNX_MAX_CONCURRENT_RUNS", "1"))
        self._run_semaphore = threading.Semaphore(max(1, limit))

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    def _ensure_session(self) -> Any:
        if self._session is not None:
            return self._session
        with self._init_lock:
            if self._session is not None:
                return self._session
            if not self.config.is_present:
                raise DetectorUnavailable("model_file_missing")
            if self.config.sha256:
                actual = _sha256(self.config.model_path)
                if actual.lower() != self.config.sha256.lower():
                    raise DetectorUnavailable("model_sha256_mismatch")

            import onnxruntime as ort  # local import: lazy dependency load

            opts = ort.SessionOptions()
            intra, inter = _resolve_threads()
            opts.intra_op_num_threads = intra
            opts.inter_op_num_threads = inter
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            self._session = ort.InferenceSession(
                str(self.config.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            return self._session

    def warmup(self) -> None:
        """Load session eagerly (optional). Does not run fake detection."""
        self._ensure_session()

    def run_raw(self, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Execute the graph and return raw outputs. For infra/tests only."""
        session = self._ensure_session()
        with self._run_semaphore:
            return session.run(None, inputs)

    def probe(self) -> dict[str, Any]:
        """Run a deterministic zero-input probe to verify graph execution."""
        session = self._ensure_session()
        inp = session.get_inputs()[0]
        shape = [1 if (not isinstance(d, int) or d <= 0) else d for d in inp.shape]
        dtype = np.float32 if inp.type == "tensor(float)" else np.float32
        x = np.zeros(shape, dtype=dtype)
        outputs = self.run_raw({inp.name: x})
        return {
            "model_id": self.config.model_id,
            "version": self.config.version,
            "input_name": inp.name,
            "input_shape": shape,
            "output_shapes": [list(o.shape) for o in outputs],
            "output_dtypes": [str(o.dtype) for o in outputs],
        }

    def detect(self, photo: PhotoInfo, image_bytes: bytes) -> DetectionResult:
        # Base class has no damage-model postprocess. It must not guess.
        if not self.config.is_damage_model:
            return DetectionResult(
                status="detector_unavailable",
                findings=None,
                repair_cost=None,
                warnings=["no_cv_model_connected"],
                model=ModelInfo(id=self.config.model_id, version=self.config.version),
            )
        # Real model path is intentionally not implemented in base class.
        return DetectionResult(
            status="detector_unavailable",
            findings=None,
            repair_cost=None,
            warnings=["detector_not_integrated"],
            model=ModelInfo(id=self.config.model_id, version=self.config.version),
        )


def default_detector() -> Detector:
    """Return the currently wired detector.

    Can be switched to a real damage detector via env configuration.
    """
    name = os.getenv("AVTOBOT_DETECTOR", "").lower()
    if name == "yolo_damage":
        from model_registry import DAMAGE_MODEL_INT8_CONFIG
        from yolo_damage_detector import YoloDamageDetector

        return YoloDamageDetector(DAMAGE_MODEL_INT8_CONFIG)
    if name == "yolo_damage_fp16":
        from model_registry import DAMAGE_MODEL_FP16_CONFIG
        from yolo_damage_detector import YoloDamageDetector

        return YoloDamageDetector(DAMAGE_MODEL_FP16_CONFIG)
    if name == "cardd_seg":
        from model_registry import CARDDS_SEG_INT8_CONFIG
        from segmentation_detector import YoloSegDetector

        return YoloSegDetector(CARDDS_SEG_INT8_CONFIG)
    if name == "fusion":
        from fusion_detector import FusionDetector

        return FusionDetector()
    if name in {"cv_pipeline", "full_pipeline"}:
        from cv_pipeline import FullCvPipelineDetector

        return FullCvPipelineDetector()
    return NoopDetector()

