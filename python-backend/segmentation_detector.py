"""YOLOv8s-seg instance-segmentation adapter (CarDD, research prototype).

Model provenance: sosa123454321/cekicin-cardd-yolov8s-seg-onnx (AGPL-3.0 card;
CarDD academic non-commercial research licence). Base model:
abdullahg7/cardd-yolov8s v2.0.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Protocol

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from detector import DetectionResult, DetectorUnavailable, ModelConfig, OnnxDetector
from schemas import Finding, ModelInfo, PhotoInfo
from yolo_damage_detector import (
    DAMAGE_TYPE_BY_LABEL,
    MIN_CONF_BY_LABEL,
    LetterboxMeta,
    _xywh_to_xyxy,
    letterbox,
    nms_class_aware,
)

MASK_DIM = 32
NUM_CLASSES = 6


@dataclass
class Segment:
    finding: Finding
    mask: np.ndarray  # bool (H, W) mask in original image coordinates


@dataclass
class SegmentDetection:
    segments: list[Segment]
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    input_shape: list[int]
    output_shapes: list[list[int]]


class SegmentationDetector(Protocol):
    name: str

    def detect_segments(self, image_bytes: bytes) -> list[Segment]:
        """Return detected damage instances with masks in original coordinates."""


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def decode_mask_prototype(coeffs: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    """Combine 32 mask coefficients with [32,H,W] prototypes -> sigmoid mask."""
    if prototypes.ndim != 3:
        raise DetectorUnavailable(f"unexpected_prototype_shape:{list(prototypes.shape)}")
    if coeffs.shape[0] != prototypes.shape[0]:
        raise DetectorUnavailable(
            f"mask_coeff_mismatch:{coeffs.shape[0]}!={prototypes.shape[0]}"
        )
    logits = np.tensordot(coeffs.astype(np.float32), prototypes.astype(np.float32), axes=(0, 0))
    return _sigmoid(logits)


def restore_mask_to_original(
    mask_proto: np.ndarray,
    bbox_xyxy_letterbox: np.ndarray,
    meta: LetterboxMeta,
) -> np.ndarray:
    """Crop prototype mask to bbox, undo letterbox, restore original (H,W) coords."""
    if mask_proto.ndim != 2:
        raise DetectorUnavailable(f"unexpected_mask_shape:{list(mask_proto.shape)}")
    proto_h, proto_w = mask_proto.shape
    if meta.input_width <= 0 or meta.input_height <= 0:
        raise DetectorUnavailable("invalid_input_size")

    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy_letterbox]
    px1 = int(max(0, np.floor(x1 * proto_w / meta.input_width)))
    py1 = int(max(0, np.floor(y1 * proto_h / meta.input_height)))
    px2 = int(min(proto_w, np.ceil(x2 * proto_w / meta.input_width)))
    py2 = int(min(proto_h, np.ceil(y2 * proto_h / meta.input_height)))
    if px2 <= px1 or py2 <= py1:
        return np.zeros((meta.orig_height, meta.orig_width), dtype=bool)

    cropped = mask_proto.copy()
    outside = np.ones_like(cropped, dtype=bool)
    outside[py1:py2, px1:px2] = False
    cropped[outside] = 0.0

    # Prototype -> letterbox input size (e.g. 160 -> 640).
    mask_img = Image.fromarray(cropped.astype(np.float32), mode="F")
    mask_img = mask_img.resize((meta.input_width, meta.input_height), Image.BILINEAR)
    full = np.asarray(mask_img, dtype=np.float32)

    # Remove letterbox padding and resize back to original image dimensions.
    new_w = max(1, int(round(meta.orig_width * meta.scale)))
    new_h = max(1, int(round(meta.orig_height * meta.scale)))
    left = int(round(meta.pad_x))
    top = int(round(meta.pad_y))
    crop = full[top : top + new_h, left : left + new_w]
    if crop.size == 0:
        return np.zeros((meta.orig_height, meta.orig_width), dtype=bool)

    restored = Image.fromarray(crop, mode="F").resize(
        (meta.orig_width, meta.orig_height), Image.BILINEAR
    )
    return np.asarray(restored, dtype=np.float32) > 0.5


def decode_seg_output(
    output0: np.ndarray,
    output1: np.ndarray,
    meta: LetterboxMeta,
    labels: list[str],
    conf_threshold: float,
    iou_threshold: float,
) -> list[Segment]:
    """Decode YOLOv8-seg outputs: boxes/scores/coeffs + prototypes -> Segments."""
    if output0.ndim == 3:
        pred = output0[0]
    elif output0.ndim == 2:
        pred = output0
    else:
        raise DetectorUnavailable(f"unexpected_output_shape:{list(output0.shape)}")

    expected_cols = 4 + len(labels) + MASK_DIM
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

    boxes_xywh = pred[:, :4].astype(np.float32)
    class_scores = pred[:, 4 : 4 + len(labels)].astype(np.float32)
    coeffs_all = pred[:, 4 + len(labels) : 4 + len(labels) + MASK_DIM].astype(np.float32)

    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]

    mins = np.full(scores.shape, float(conf_threshold), dtype=np.float32)
    for i, label in enumerate(labels):
        floor = MIN_CONF_BY_LABEL.get(label)
        if floor is not None:
            mins[class_ids == i] = np.maximum(mins[class_ids == i], float(floor))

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

    segments: list[Segment] = []
    for box, score, cls_id, coeffs in zip(boxes, scores, class_ids, coeffs_all):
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

        label = labels[int(cls_id)] if int(cls_id) < len(labels) else str(int(cls_id))
        finding = Finding(
            class_id=int(cls_id),
            label=label,
            damage_type=DAMAGE_TYPE_BY_LABEL.get(label, label),
            confidence=round(float(score), 6),
            bbox_xyxy=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
        )
        segments.append(Segment(finding=finding, mask=mask_orig))

    segments.sort(key=lambda s: s.finding.confidence, reverse=True)
    return segments


def draw_segments(image_bytes: bytes, segments: list[Segment]) -> bytes:
    """Draw bbox + mask contour overlay as JPEG bytes."""
    with Image.open(BytesIO(image_bytes)) as img:
        base = img.convert("RGB")
    arr = np.asarray(base).copy()
    draw = ImageDraw.Draw(base)
    font = ImageFont.load_default()

    palette = [
        (255, 64, 64),
        (255, 170, 0),
        (0, 200, 120),
        (0, 160, 255),
        (180, 80, 255),
        (255, 0, 180),
    ]
    for idx, seg in enumerate(segments):
        color = palette[idx % len(palette)]
        mask = np.asarray(seg.mask, dtype=bool)
        if mask.shape[:2] == arr.shape[:2] and mask.any():
            mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
            inner = mask_img.filter(ImageFilter.MinFilter(3))
            outline = mask & ~(np.asarray(inner) > 127)
            arr[outline] = (
                0.35 * arr[outline] + 0.65 * np.array(color, dtype=np.float32)
            ).astype(np.uint8)
            # Light translucent fill inside mask.
            fill = mask & ~outline
            arr[fill] = (
                0.85 * arr[fill] + 0.15 * np.array(color, dtype=np.float32)
            ).astype(np.uint8)

    vis = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(vis)
    for idx, seg in enumerate(segments):
        color = palette[idx % len(palette)]
        x1, y1, x2, y2 = seg.finding.bbox_xyxy
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text = f"{seg.finding.label} {seg.finding.confidence:.2f}"
        y_text = max(0, y1 - 12)
        draw.text((x1 + 2, y_text), text, fill=(255, 255, 255), font=font)
        draw.text((x1 + 1, y_text - 1), text, fill=(0, 0, 0), font=font)
    out = BytesIO()
    vis.save(out, format="JPEG", quality=90)
    return out.getvalue()


class YoloSegDetector(OnnxDetector):
    """CarDD YOLOv8s-seg ONNX detector with instance masks."""

    name = "cardd_seg_onnx"

    def analyze(self, image_bytes: bytes) -> SegmentDetection:
        if not self.config.is_damage_model:
            raise DetectorUnavailable("detector_not_configured")
        if not image_bytes:
            raise DetectorUnavailable("empty_image_bytes")

        t0 = time.perf_counter()
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                img.load()
                input_tensor, meta = letterbox(
                    img, size=self.config.input_shape[-1], color=114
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
            segments = decode_seg_output(
                outputs[0],
                outputs[1],
                meta=meta,
                labels=self.config.labels,
                conf_threshold=self.config.confidence_threshold,
                iou_threshold=self.config.iou_threshold,
            )
        except DetectorUnavailable:
            raise
        except Exception as exc:
            raise DetectorUnavailable(f"postprocess_failed:{type(exc).__name__}") from exc
        postprocess_ms = (time.perf_counter() - t2) * 1000.0

        return SegmentDetection(
            segments=segments,
            preprocess_ms=preprocess_ms,
            inference_ms=inference_ms,
            postprocess_ms=postprocess_ms,
            input_shape=list(input_tensor.shape),
            output_shapes=[list(o.shape) for o in outputs],
        )

    def detect_segments(self, image_bytes: bytes) -> list[Segment]:
        return self.analyze(image_bytes).segments

    def warmup(self) -> None:
        super().warmup()
        # Exercise one real run so the first request is not paying graph init.
        self.run_raw(
            {
                self.config.input_name: np.zeros(
                    self.config.input_shape, dtype=np.float32
                )
            }
        )

    def detect(self, photo: PhotoInfo, image_bytes: bytes) -> DetectionResult:
        analysis = self.analyze(image_bytes)
        findings = [seg.finding for seg in analysis.segments]
        return DetectionResult(
            status="ok",
            findings=findings,
            repair_cost=None,
            warnings=[],
            model=ModelInfo(id=self.config.model_id, version=self.config.version),
        )
