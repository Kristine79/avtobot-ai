"""Car parts instance-segmentation detector (P0.6 research prototype).

Model: tommy33355/damagelens-onnx / car_parts_seg.onnx (revision 50bcc7ec...)
Base weights: Majorburn/yolov11-carparts-seg (YOLO11n-seg, 23 classes, AGPL-3.0).
CPU inference via ONNX Runtime only; no PyTorch/Ultralytics dependency.

The model has its own class list (23 entries) stored both in the pinned registry
and in ONNX metadata `names`. Only those classes are supported. In particular we
do NOT infer left/right side from pixel position: side-specific names come only
from the model's own labels (e.g. front_left_door).
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
import threading
import time
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Literal

import numpy as np
from PIL import Image

from detector import DetectorUnavailable, ModelConfig
from model_registry import CAR_PART_LABELS, CAR_PARTS_SEG_CONFIG
from segmentation_detector import (
    MASK_DIM,
    decode_mask_prototype,
    restore_mask_to_original,
)
from yolo_damage_detector import (
    LetterboxMeta,
    _xywh_to_xyxy,
    nms_class_aware,
)

PartSide = Literal["left", "right", "unspecified"]


@dataclass(frozen=True)
class PartClassInfo:
    """Normalized catalog entry for one of the model's real classes."""

    class_id: int
    label: str          # exact ONNX label
    canonical_id: str   # stable normalized id (same as label)
    name_en: str
    name_ru: str
    side: PartSide = "unspecified"  # only when encoded in the model label
    is_car_part: bool = True


# Exactly the 23 classes returned by ONNX metadata `names`.
PART_CATALOG: tuple[PartClassInfo, ...] = (
    PartClassInfo(0, "back_bumper", "back_bumper", "Rear bumper", "задний бампер"),
    PartClassInfo(1, "back_door", "back_door", "Rear door", "задняя дверь"),
    PartClassInfo(2, "back_glass", "back_glass", "Rear glass", "заднее стекло"),
    PartClassInfo(3, "back_left_door", "back_left_door", "Rear left door", "задняя левая дверь", "left"),
    PartClassInfo(4, "back_left_light", "back_left_light", "Rear left light", "задний левый фонарь", "left"),
    PartClassInfo(5, "back_light", "back_light", "Rear light", "задний фонарь"),
    PartClassInfo(6, "back_right_door", "back_right_door", "Rear right door", "задняя правая дверь", "right"),
    PartClassInfo(7, "back_right_light", "back_right_light", "Rear right light", "задний правый фонарь", "right"),
    PartClassInfo(8, "front_bumper", "front_bumper", "Front bumper", "передний бампер"),
    PartClassInfo(9, "front_door", "front_door", "Front door", "передняя дверь"),
    PartClassInfo(10, "front_glass", "front_glass", "Front glass / windshield", "переднее стекло (лобовое)"),
    PartClassInfo(11, "front_left_door", "front_left_door", "Front left door", "передняя левая дверь", "left"),
    PartClassInfo(12, "front_left_light", "front_left_light", "Front left light", "передняя левая фара", "left"),
    PartClassInfo(13, "front_light", "front_light", "Front light", "передняя фара"),
    PartClassInfo(14, "front_right_door", "front_right_door", "Front right door", "передняя правая дверь", "right"),
    PartClassInfo(15, "front_right_light", "front_right_light", "Front right light", "передняя правая фара", "right"),
    PartClassInfo(16, "hood", "hood", "Hood", "капот"),
    PartClassInfo(17, "left_mirror", "left_mirror", "Left mirror", "левое зеркало", "left"),
    PartClassInfo(18, "object", "object", "Object (non-part)", "объект (не деталь)", is_car_part=False),
    PartClassInfo(19, "right_mirror", "right_mirror", "Right mirror", "правое зеркало", "right"),
    PartClassInfo(20, "tailgate", "tailgate", "Tailgate", "крышка багажника (tailgate)"),
    PartClassInfo(21, "trunk", "trunk", "Trunk", "багажник"),
    PartClassInfo(22, "wheel", "wheel", "Wheel", "колесо"),
)

PART_BY_LABEL = {p.label: p for p in PART_CATALOG}
PART_BY_ID = {p.class_id: p for p in PART_CATALOG}


def get_part_class(label_or_id: str | int) -> PartClassInfo | None:
    if isinstance(label_or_id, int):
        return PART_BY_ID.get(label_or_id)
    key = str(label_or_id).strip().lower().replace("-", "_").replace(" ", "_")
    return PART_BY_LABEL.get(key)


def normalize_part_label(label_or_id: str | int) -> PartClassInfo:
    """Return normalized catalog entry or raise ValueError (never invent a part)."""
    info = get_part_class(label_or_id)
    if info is None:
        raise ValueError(f"unknown_part_class:{label_or_id}")
    return info


def parts_catalog_dicts() -> list[dict[str, Any]]:
    return [
        {
            "class_id": p.class_id,
            "label": p.label,
            "canonical_id": p.canonical_id,
            "name_en": p.name_en,
            "name_ru": p.name_ru,
            "side": p.side,
            "is_car_part": p.is_car_part,
        }
        for p in PART_CATALOG
    ]


def parse_names_metadata(raw: str | None) -> list[str] | None:
    """Parse Ultralytics ONNX metadata `names` (python dict string)."""
    if not raw:
        return None
    try:
        parsed = ast.literal_eval(raw)
    except Exception as exc:
        raise DetectorUnavailable("invalid_names_metadata") from exc
    if isinstance(parsed, dict):
        try:
            return [str(parsed[k]) for k in sorted(parsed, key=lambda x: int(x))]
        except Exception as exc:
            raise DetectorUnavailable("invalid_names_metadata") from exc
    if isinstance(parsed, (list, tuple)):
        return [str(x) for x in parsed]
    raise DetectorUnavailable("invalid_names_metadata")


@dataclass
class PartDetection:
    class_id: int
    label: str
    canonical_id: str
    name_en: str
    name_ru: str
    side: PartSide
    is_car_part: bool
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    mask: np.ndarray  # bool (H, W) in original image coordinates
    source_index: int = 0

    @property
    def mask_area(self) -> int:
        return int(self.mask.sum())

    def to_dict(self, include_mask: bool = False) -> dict[str, Any]:
        out = {
            "class_id": self.class_id,
            "label": self.label,
            "canonical_id": self.canonical_id,
            "name_en": self.name_en,
            "name_ru": self.name_ru,
            "side": self.side,
            "is_car_part": self.is_car_part,
            "confidence": round(float(self.confidence), 6),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "mask_area": self.mask_area,
        }
        if include_mask:
            out["mask"] = self.mask.astype(bool)
        return out


@dataclass
class PartsAnalysis:
    parts: list[PartDetection]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    input_shape: list[int]
    output_shapes: list[list[int]]
    model_id: str
    model_version: str
    labels: list[str] = field(default_factory=list)


def letterbox_parts(
    image: Image.Image,
    *,
    max_side: int = 640,
    stride: int = 32,
    color: int = 114,
) -> tuple[np.ndarray, LetterboxMeta]:
    """Letterbox RGB image to long side <= max_side, H/W multiples of stride."""
    src = image.convert("RGB")
    orig_w, orig_h = src.size
    if orig_w <= 0 or orig_h <= 0:
        raise DetectorUnavailable("invalid_image_dimensions")

    scale = min(max_side / orig_w, max_side / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    canvas_w = max(stride, int(math.ceil(new_w / stride) * stride))
    canvas_h = max(stride, int(math.ceil(new_h / stride) * stride))

    resized = src.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (color, color, color))
    left = (canvas_w - new_w) // 2
    top = (canvas_h - new_h) // 2
    canvas.paste(resized, (left, top))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, axis=0)
    meta = LetterboxMeta(
        scale=scale,
        pad_x=float(left),
        pad_y=float(top),
        orig_width=orig_w,
        orig_height=orig_h,
        input_width=canvas_w,
        input_height=canvas_h,
    )
    return np.ascontiguousarray(arr), meta


def decode_parts_output(
    output0: np.ndarray,
    output1: np.ndarray,
    meta: LetterboxMeta,
    labels: list[str] | None = None,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    per_class_thresholds: dict[str, float] | None = None,
) -> list[PartDetection]:
    """Decode YOLO11n-seg car parts outputs into PartDetection objects."""
    active_labels = list(labels) if labels is not None else list(CAR_PART_LABELS)
    if output0.ndim == 3:
        if output0.shape[0] != 1:
            raise DetectorUnavailable(f"unexpected_batch_size:{list(output0.shape)}")
        pred = output0[0]
    elif output0.ndim == 2:
        pred = output0
    else:
        raise DetectorUnavailable(f"unexpected_output_shape:{list(output0.shape)}")

    expected_cols = 4 + len(active_labels) + MASK_DIM
    if pred.ndim != 2:
        raise DetectorUnavailable(f"unexpected_output_shape:{list(output0.shape)}")
    if pred.shape[1] != expected_cols and pred.shape[0] == expected_cols:
        pred = pred.T
    if pred.shape[1] != expected_cols:
        raise DetectorUnavailable(f"unexpected_output_layout:{list(output0.shape)}")

    prototypes = output1
    if prototypes.ndim == 4:
        if prototypes.shape[0] != 1:
            raise DetectorUnavailable(f"unexpected_batch_size:{list(prototypes.shape)}")
        prototypes = prototypes[0]
    if prototypes.ndim != 3 or prototypes.shape[0] != MASK_DIM:
        raise DetectorUnavailable(f"unexpected_prototype_shape:{list(output1.shape)}")

    if pred.shape[0] == 0:
        return []

    boxes_xywh = pred[:, :4].astype(np.float32)
    class_scores = pred[:, 4 : 4 + len(active_labels)].astype(np.float32)
    coeffs_all = pred[:, 4 + len(active_labels) : expected_cols].astype(np.float32)

    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]

    mins = np.full(scores.shape, float(conf_threshold), dtype=np.float32)
    for idx, label in enumerate(active_labels):
        floor = (per_class_thresholds or {}).get(label)
        if floor is not None:
            mins[class_ids == idx] = np.maximum(mins[class_ids == idx], float(floor))

    keep_mask = scores >= mins
    if not np.any(keep_mask):
        return []

    boxes_xywh = boxes_xywh[keep_mask]
    scores = scores[keep_mask]
    class_ids = class_ids[keep_mask]
    coeffs_all = coeffs_all[keep_mask]
    boxes = _xywh_to_xyxy(boxes_xywh)

    keep = nms_class_aware(boxes, scores, class_ids, iou_threshold=iou_threshold)
    if not keep:
        return []

    keep_idx = np.array(keep, dtype=np.int64)
    boxes = boxes[keep_idx]
    scores = scores[keep_idx]
    class_ids = class_ids[keep_idx]
    coeffs_all = coeffs_all[keep_idx]

    parts: list[PartDetection] = []
    for det_idx, (box, score, cls_id, coeffs) in enumerate(
        zip(boxes, scores, class_ids, coeffs_all)
    ):
        label = active_labels[int(cls_id)] if int(cls_id) < len(active_labels) else str(int(cls_id))
        info = get_part_class(label)
        if info is None:
            raise DetectorUnavailable(f"unknown_part_class:{label}")

        mask_proto = decode_mask_prototype(coeffs, prototypes)
        mask_orig = restore_mask_to_original(mask_proto, box, meta)

        box_orig = box.copy()
        box_orig[[0, 1, 2, 3]] = [
            box_orig[0] - meta.pad_x,
            box_orig[1] - meta.pad_y,
            box_orig[2] - meta.pad_x,
            box_orig[3] - meta.pad_y,
        ]
        box_orig = box_orig / max(meta.scale, 1e-9)
        x1 = float(np.clip(box_orig[0], 0, meta.orig_width))
        y1 = float(np.clip(box_orig[1], 0, meta.orig_height))
        x2 = float(np.clip(box_orig[2], 0, meta.orig_width))
        y2 = float(np.clip(box_orig[3], 0, meta.orig_height))
        if x2 <= x1 or y2 <= y1:
            continue

        parts.append(
            PartDetection(
                class_id=info.class_id,
                label=info.label,
                canonical_id=info.canonical_id,
                name_en=info.name_en,
                name_ru=info.name_ru,
                side=info.side,
                is_car_part=info.is_car_part,
                confidence=round(float(score), 6),
                bbox_xyxy=(round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)),
                mask=mask_orig,
                source_index=det_idx,
            )
        )
    parts.sort(key=lambda p: p.confidence, reverse=True)
    return parts


class PartsDetector:
    """Lazy, thread-safe ONNX Runtime detector for car parts segmentation."""

    name = "car_parts_seg_onnx"

    def __init__(
        self,
        config: ModelConfig = CAR_PARTS_SEG_CONFIG,
        *,
        max_concurrent_runs: int | None = None,
    ) -> None:
        self.config = config
        self._session: Any = None
        self._init_lock = threading.Lock()
        limit = int(max_concurrent_runs or os.getenv("ONNX_MAX_CONCURRENT_RUNS", "1"))
        self._run_semaphore = threading.Semaphore(max(1, limit))
        self.model_labels: list[str] = list(config.labels)
        self._metadata_checked = False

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
                h = hashlib.sha256()
                with self.config.model_path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(chunk)
                if h.hexdigest().lower() != self.config.sha256.lower():
                    raise DetectorUnavailable("model_sha256_mismatch")

            import onnxruntime as ort

            intra = max(1, int(os.getenv("ONNX_INTRA_OP_THREADS", "1")))
            inter = max(1, int(os.getenv("ONNX_INTER_OP_THREADS", "1")))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = intra
            opts.inter_op_num_threads = inter
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            # Export note: graph was optimized offline with ORT_ENABLE_EXTENDED;
            # recommended load mode is ORT_DISABLE_ALL.
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            session = ort.InferenceSession(
                str(self.config.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._validate_session_metadata(session)
            self._session = session
            return session

    def _validate_session_metadata(self, session: Any) -> None:
        if self._metadata_checked:
            return
        meta = session.get_modelmeta().custom_metadata_map or {}
        names = parse_names_metadata(meta.get("names"))
        if names is not None:
            if names != list(self.config.labels):
                raise DetectorUnavailable("unexpected_model_labels")
            self.model_labels = names
        # Validate tensor names/rank minimally.
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if not inputs or inputs[0].name != self.config.input_name:
            raise DetectorUnavailable("unexpected_input_name")
        if len(outputs) < 2:
            raise DetectorUnavailable("unexpected_outputs_count")
        self._metadata_checked = True

    def warmup(self) -> None:
        self._ensure_session()

    def run_raw(self, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        session = self._ensure_session()
        with self._run_semaphore:
            return session.run(None, inputs)

    def analyze(self, image_bytes: bytes) -> PartsAnalysis:
        if not image_bytes:
            raise DetectorUnavailable("empty_image_bytes")

        t0 = time.perf_counter()
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                img.load()
                input_tensor, meta = letterbox_parts(
                    img, max_side=self.config.input_shape[-1]
                )
        except DetectorUnavailable:
            raise
        except Exception as exc:
            raise DetectorUnavailable(f"preprocess_failed:{type(exc).__name__}") from exc
        preprocess_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        try:
            outputs = self.run_raw({self.config.input_name: input_tensor})
        except DetectorUnavailable:
            raise
        except Exception as exc:
            raise DetectorUnavailable(f"inference_failed:{type(exc).__name__}") from exc
        inference_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        if len(outputs) < 2:
            raise DetectorUnavailable(f"unexpected_outputs_count:{len(outputs)}")
        try:
            parts = decode_parts_output(
                outputs[0],
                outputs[1],
                meta=meta,
                labels=self.model_labels,
                conf_threshold=self.config.confidence_threshold,
                iou_threshold=self.config.iou_threshold,
            )
        except DetectorUnavailable:
            raise
        except Exception as exc:
            raise DetectorUnavailable(f"postprocess_failed:{type(exc).__name__}") from exc
        postprocess_ms = (time.perf_counter() - t2) * 1000.0

        return PartsAnalysis(
            parts=parts,
            preprocess_ms=preprocess_ms,
            inference_ms=inference_ms,
            postprocess_ms=postprocess_ms,
            input_shape=list(input_tensor.shape),
            output_shapes=[list(o.shape) for o in outputs],
            model_id=self.config.model_id,
            model_version=self.config.version,
            labels=list(self.model_labels),
        )

    def detect_parts(self, image_bytes: bytes) -> list[PartDetection]:
        return self.analyze(image_bytes).parts
