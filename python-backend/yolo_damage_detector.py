"""YOLOv11 ONNX damage detector (research prototype).

Model provenance: sosa123454321/cekicin-damage-yolo11m-neg-onnx (AGPL-3.0 card).
Used for non-commercial research/portfolio evaluation in this project.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from detector import DetectionResult, DetectorUnavailable, ModelConfig, OnnxDetector
from schemas import Finding, ModelInfo, PhotoInfo


DAMAGE_TYPE_BY_LABEL = {
    "dent": "dent",
    "scratch": "scratch",
    "crack": "crack",
    "glass_shatter": "glass",
    "lamp_broken": "lamp",
    "tire_flat": "tyre",
}

# Per-class minimum confidence from labels.json (reduces obvious false positives).
MIN_CONF_BY_LABEL = {
    "lamp_broken": 0.60,
    "tire_flat": 0.60,
}


@dataclass(frozen=True)
class LetterboxMeta:
    scale: float
    pad_x: float
    pad_y: float
    orig_width: int
    orig_height: int
    input_width: int
    input_height: int


def letterbox(image: Image.Image, size: int = 640, color: int = 114) -> tuple[np.ndarray, LetterboxMeta]:
    src = image.convert("RGB")
    orig_w, orig_h = src.size
    if orig_w <= 0 or orig_h <= 0:
        raise DetectorUnavailable("invalid_image_dimensions")

    scale = min(size / orig_w, size / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    resized = src.resize((new_w, new_h), Image.BILINEAR)

    canvas = Image.new("RGB", (size, size), (color, color, color))
    pad_x = (size - new_w) / 2
    pad_y = (size - new_h) / 2
    left = int(round(pad_x))
    top = int(round(pad_y))
    canvas.paste(resized, (left, top))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0  # HWC RGB
    arr = np.transpose(arr, (2, 0, 1))  # CHW
    arr = np.expand_dims(arr, axis=0)  # NCHW
    meta = LetterboxMeta(
        scale=scale,
        pad_x=left,
        pad_y=top,
        orig_width=orig_w,
        orig_height=orig_h,
        input_width=size,
        input_height=size,
    )
    return np.ascontiguousarray(arr), meta


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = boxes.copy()
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return out


def _iou_one(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, others[:, 2] - others[:, 0]) * np.maximum(0.0, others[:, 3] - others[:, 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def nms_class_aware(boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, iou_threshold: float) -> list[int]:
    keep: list[int] = []
    for cls in np.unique(class_ids):
        idxs = np.where(class_ids == cls)[0]
        order = idxs[np.argsort(scores[idxs])[::-1]]
        while len(order) > 0:
            i = int(order[0])
            keep.append(i)
            if len(order) == 1:
                break
            rest = order[1:]
            ious = _iou_one(boxes[i], boxes[rest])
            order = rest[ious <= iou_threshold]
    return keep


def decode_yolo_output(
    output: np.ndarray,
    meta: LetterboxMeta,
    labels: list[str],
    conf_threshold: float,
    iou_threshold: float,
) -> list[Finding]:
    # Accept [1,10,8400] or [1,8400,10] or [10,8400]
    pred = output
    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2:
        raise DetectorUnavailable(f"unexpected_output_shape:{list(output.shape)}")

    # shape to [N, C]
    if pred.shape[0] == 4 + len(labels) and pred.shape[1] != 4 + len(labels):
        pred = pred.T
    if pred.shape[1] != 4 + len(labels):
        raise DetectorUnavailable(f"unexpected_output_layout:{list(output.shape)}")

    boxes_xywh = pred[:, :4]
    class_scores = pred[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]

    # Per-class thresholds.
    mins = np.full(scores.shape, conf_threshold, dtype=np.float32)
    for i, label in enumerate(labels):
        floor = MIN_CONF_BY_LABEL.get(label)
        if floor is not None:
            mins[class_ids == i] = np.maximum(mins[class_ids == i], float(floor))

    mask = scores >= mins
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]
    boxes = _xywh_to_xyxy(boxes_xywh)

    keep = nms_class_aware(boxes, scores, class_ids, iou_threshold=iou_threshold)
    if not keep:
        return []

    boxes = boxes[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]

    # Scale back to original image coordinates.
    boxes[:, [0, 2]] -= meta.pad_x
    boxes[:, [1, 3]] -= meta.pad_y
    boxes[:, :4] /= max(meta.scale, 1e-9)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, meta.orig_width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, meta.orig_height)

    findings: list[Finding] = []
    for box, score, cls_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        if x2 <= x1 or y2 <= y1:
            continue
        label = labels[int(cls_id)] if int(cls_id) < len(labels) else str(int(cls_id))
        findings.append(
            Finding(
                class_id=int(cls_id),
                label=label,
                damage_type=DAMAGE_TYPE_BY_LABEL.get(label, label),
                confidence=round(float(score), 6),
                bbox_xyxy=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            )
        )

    findings.sort(key=lambda f: f.confidence, reverse=True)
    return findings


def draw_findings(image_bytes: bytes, findings: list[Finding]) -> bytes:
    with Image.open(BytesIO(image_bytes)) as img:
        vis = img.convert("RGB")
        draw = ImageDraw.Draw(vis)
        font = ImageFont.load_default()
        for f in findings:
            x1, y1, x2, y2 = f.bbox_xyxy
            draw.rectangle([x1, y1, x2, y2], outline=(255, 64, 64), width=3)
            text = f"{f.label} {f.confidence:.2f}"
            y_text = max(0, y1 - 12)
            draw.text((x1 + 2, y_text), text, fill=(255, 255, 0), font=font)
        out = BytesIO()
        vis.save(out, format="JPEG", quality=90)
        return out.getvalue()


class YoloDamageDetector(OnnxDetector):
    """Real ONNX damage detector for the Cekicin YOLO11m damage model."""

    name = "yolo_damage_onnx"

    def detect(self, photo: PhotoInfo, image_bytes: bytes) -> DetectionResult:
        if not self.config.is_damage_model:
            return super().detect(photo, image_bytes)
        if not image_bytes:
            raise DetectorUnavailable("empty_image_bytes")

        try:
            with Image.open(BytesIO(image_bytes)) as img:
                img.load()
                input_tensor, meta = letterbox(img, size=self.config.input_shape[-1], color=114)
        except DetectorUnavailable:
            raise
        except Exception as exc:
            raise DetectorUnavailable(f"preprocess_failed:{type(exc).__name__}") from exc

        try:
            outputs = self.run_raw({self.config.input_name: input_tensor})
        except DetectorUnavailable:
            raise
        except Exception as exc:
            raise DetectorUnavailable(f"inference_failed:{type(exc).__name__}") from exc

        if not outputs:
            raise DetectorUnavailable("empty_model_output")

        try:
            findings = decode_yolo_output(
                outputs[0],
                meta=meta,
                labels=self.config.labels,
                conf_threshold=self.config.confidence_threshold,
                iou_threshold=self.config.iou_threshold,
            )
        except DetectorUnavailable:
            raise
        except Exception as exc:
            raise DetectorUnavailable(f"postprocess_failed:{type(exc).__name__}") from exc

        return DetectionResult(
            status="ok",
            findings=findings,  # [] means real run: no damage found
            repair_cost=None,
            warnings=[],
            model=ModelInfo(id=self.config.model_id, version=self.config.version),
        )
