from io import BytesIO
from types import MethodType

import numpy as np
import pytest
from PIL import Image

from detector import DetectorUnavailable
from model_registry import CARDDS_SEG_INT8_CONFIG, DAMAGE_MODEL_INT8_CONFIG
from segmentation_detector import (
    MASK_DIM,
    Segment,
    YoloSegDetector,
    decode_mask_prototype,
    decode_seg_output,
    restore_mask_to_original,
)
from yolo_damage_detector import (
    YoloDamageDetector,
    _xywh_to_xyxy,
    decode_yolo_output,
    letterbox,
    nms_class_aware,
)

LABELS = ["dent", "scratch", "crack", "glass_shatter", "lamp_broken", "tire_flat"]


def make_image(width=800, height=600, color="white"):
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG")
    return buf.getvalue()


def test_letterbox_landscape_shape_padding_and_normalization():
    img = Image.new("RGB", (800, 600), (255, 0, 0))
    arr, meta = letterbox(img, size=640, color=114)
    assert arr.shape == (1, 3, 640, 640)
    assert arr.dtype == np.float32
    assert meta.scale == pytest.approx(0.8)
    assert meta.pad_x == 0 and meta.pad_y == 80
    assert meta.orig_width == 800 and meta.orig_height == 600
    assert 0.0 <= float(arr.min()) <= float(arr.max()) <= 1.0
    # Top padding must be grey 114/255; bottom row of content is red.
    assert float(arr[0, 0, 0, 0]) == pytest.approx(114 / 255, abs=1e-3)
    assert float(arr[0, 0, 400, 320]) > 0.9  # red channel inside image
    assert float(arr[0, 1, 400, 320]) < 0.1


def test_letterbox_portrait_shape_padding():
    img = Image.new("RGB", (480, 640), "white")
    arr, meta = letterbox(img, size=640, color=114)
    assert arr.shape == (1, 3, 640, 640)
    assert meta.scale == pytest.approx(1.0)
    assert meta.pad_x == 80 and meta.pad_y == 0


def test_letterbox_square_has_no_padding():
    img = Image.new("RGB", (640, 640), "white")
    arr, meta = letterbox(img, size=640, color=114)
    assert arr.shape == (1, 3, 640, 640)
    assert meta.scale == pytest.approx(1.0)
    assert meta.pad_x == 0 and meta.pad_y == 0


def test_yolo_decode_restores_original_coordinates():
    meta = None
    img = Image.new("RGB", (800, 600), "white")
    _, meta = letterbox(img, size=640, color=114)
    out = np.zeros((1, 10, 8400), dtype=np.float32)
    # cx=320, cy=320, w=64, h=32 in letterbox coords; dent score 0.9.
    out[0, 0, 0] = 320
    out[0, 1, 0] = 320
    out[0, 2, 0] = 64
    out[0, 3, 0] = 32
    out[0, 4 + 0, 0] = 0.9  # dent
    findings = decode_yolo_output(out, meta, LABELS, 0.1, 0.45)
    assert len(findings) == 1
    f = findings[0]
    assert f.label == "dent" and f.confidence == pytest.approx(0.9)
    assert f.bbox_xyxy == pytest.approx([360.0, 280.0, 440.0, 320.0])


def test_yolo_decode_accepts_transposed_layout():
    img = Image.new("RGB", (640, 480), "white")
    _, meta = letterbox(img, size=640, color=114)
    out = np.zeros((1, 8400, 10), dtype=np.float32)
    out[0, 0, 0:4] = [320, 320, 100, 100]
    out[0, 0, 4 + 1] = 0.8  # scratch
    findings = decode_yolo_output(out, meta, LABELS, 0.1, 0.45)
    assert len(findings) == 1 and findings[0].label == "scratch"


def test_yolo_decode_empty_and_malformed_outputs():
    img = Image.new("RGB", (640, 480), "white")
    _, meta = letterbox(img, size=640, color=114)
    empty = np.zeros((1, 10, 8400), dtype=np.float32)
    assert decode_yolo_output(empty, meta, LABELS, 0.1, 0.45) == []
    with pytest.raises(DetectorUnavailable):
        decode_yolo_output(np.zeros((1, 5, 8400), dtype=np.float32), meta, LABELS, 0.1, 0.45)
    with pytest.raises(DetectorUnavailable):
        decode_yolo_output(np.zeros((1, 4, 4), dtype=np.float32), meta, LABELS, 0.1, 0.45)


def test_confidence_thresholds_and_per_class_floors():
    img = Image.new("RGB", (640, 480), "white")
    _, meta = letterbox(img, size=640, color=114)
    out = np.zeros((1, 10, 8400), dtype=np.float32)
    # idx 0: dent 0.05 (below base 0.10) -> drop
    out[0, :, 0] = 0
    out[0, 0:4, 0] = [100, 100, 50, 50]
    out[0, 4 + 0, 0] = 0.05
    # idx 1: dent 0.5 -> keep
    out[0, 0:4, 1] = [200, 200, 50, 50]
    out[0, 4 + 0, 1] = 0.5
    # idx 2: lamp_broken 0.5 -> drop (floor 0.6)
    out[0, 0:4, 2] = [300, 300, 50, 50]
    out[0, 4 + 4, 2] = 0.5
    # idx 3: lamp_broken 0.65 -> keep
    out[0, 0:4, 3] = [400, 400, 50, 50]
    out[0, 4 + 4, 3] = 0.65
    findings = decode_yolo_output(out, meta, LABELS, 0.10, 0.45)
    assert sorted(f.label for f in findings) == ["dent", "lamp_broken"]
    assert sorted(round(f.confidence, 2) for f in findings) == [0.5, 0.65]


def test_class_aware_nms_keeps_different_classes_and_suppresses_same_class():
    boxes = np.array(
        [[10, 10, 100, 100], [12, 12, 98, 98], [10, 10, 100, 100]], dtype=np.float32
    )
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    classes = np.array([0, 0, 1], dtype=np.int64)
    keep = sorted(nms_class_aware(boxes, scores, classes, 0.45))
    assert keep == [0, 2]


def test_xywh_to_xyxy():
    boxes = _xywh_to_xyxy(
        np.array([[320, 320, 64, 32], [100, 50, 20, 10]], dtype=np.float32)
    )
    assert boxes[0].tolist() == pytest.approx([288, 304, 352, 336])
    assert boxes[1].tolist() == pytest.approx([90, 45, 110, 55])


def _seg_outputs(box_cx=320, box_cy=320, box_w=100, box_h=100, score=0.9, cls=0):
    out0 = np.zeros((1, 42, 10), dtype=np.float32)
    out0[0, 0, 0] = box_cx
    out0[0, 1, 0] = box_cy
    out0[0, 2, 0] = box_w
    out0[0, 3, 0] = box_h
    out0[0, 4 + cls, 0] = score
    out0[0, 10, 0] = 2.0  # mask coefficient for prototype channel 0
    prototypes = np.zeros((1, MASK_DIM, 160, 160), dtype=np.float32)
    prototypes[0, 0, :, :] = 0.0  # sigmoid(0)=0.5 boundary; coeff*0 +? actually logits 0 => 0.5
    # Use logits = 2.0 * 1.0 = 2.0 => sigmoid 0.88 > 0.5
    prototypes[0, 0, :, :] = 1.0
    return out0, prototypes


def test_seg_decode_masks_and_bbox_in_original_coordinates():
    img = Image.new("RGB", (800, 600), "white")
    _, meta = letterbox(img, size=640, color=114)
    out0, prototypes = _seg_outputs()
    segments = decode_seg_output(out0, prototypes, meta, LABELS, 0.25, 0.45)
    assert len(segments) == 1
    seg = segments[0]
    assert seg.finding.label == "dent"
    assert seg.finding.confidence == pytest.approx(0.9)
    assert seg.mask.shape == (600, 800)
    assert seg.mask.dtype == bool
    assert seg.mask.any()
    # bbox [320+-50, 320+-50] in letterbox -> orig y minus pad 80, /0.8
    assert seg.finding.bbox_xyxy == pytest.approx([337.5, 237.5, 462.5, 362.5])


def test_seg_decode_no_detections_returns_empty_list():
    img = Image.new("RGB", (640, 480), "white")
    _, meta = letterbox(img, size=640, color=114)
    out0 = np.zeros((1, 42, 10), dtype=np.float32)
    prototypes = np.zeros((1, MASK_DIM, 160, 160), dtype=np.float32)
    assert decode_seg_output(out0, prototypes, meta, LABELS, 0.25, 0.45) == []


def test_seg_decode_rejects_unexpected_tensors():
    img = Image.new("RGB", (640, 480), "white")
    _, meta = letterbox(img, size=640, color=114)
    with pytest.raises(DetectorUnavailable):
        decode_seg_output(
            np.zeros((1, 42, 10), dtype=np.float32),
            np.zeros((1, 16, 160, 160), dtype=np.float32),  # wrong channels
            meta, LABELS, 0.25, 0.45,
        )
    with pytest.raises(DetectorUnavailable):
        decode_seg_output(
            np.zeros((1, 10, 10), dtype=np.float32),
            np.zeros((1, 32, 160, 160), dtype=np.float32),  # wrong columns
            meta, LABELS, 0.25, 0.45,
        )
    with pytest.raises(DetectorUnavailable):
        decode_mask_prototype(np.ones(32, dtype=np.float32), np.zeros((16, 10, 10), dtype=np.float32))


def test_restore_mask_to_original_rejects_wrong_shape():
    img = Image.new("RGB", (640, 480), "white")
    _, meta = letterbox(img, size=640, color=114)
    with pytest.raises(DetectorUnavailable):
        restore_mask_to_original(np.zeros((10, 10, 10)), np.array([0, 0, 10, 10]), meta)


def test_yolo_damage_detector_error_handling_on_non_image():
    detector = YoloDamageDetector(DAMAGE_MODEL_INT8_CONFIG)
    with pytest.raises(DetectorUnavailable) as exc:
        detector.detect(photo=None, image_bytes=b"not-an-image")
    assert "preprocess_failed" in str(exc.value)


def test_yolo_damage_detector_inference_failure_maps_to_unavailable():
    detector = YoloDamageDetector(DAMAGE_MODEL_INT8_CONFIG)

    def boom(self, inputs):
        raise RuntimeError("onnx boom")

    detector.run_raw = MethodType(boom, detector)
    with pytest.raises(DetectorUnavailable) as exc:
        detector.detect(photo=None, image_bytes=make_image(800, 600))
    assert "inference_failed" in str(exc.value)


def test_yolo_damage_detector_detect_with_synthetic_output():
    detector = YoloDamageDetector(DAMAGE_MODEL_INT8_CONFIG)
    out = np.zeros((1, 10, 8400), dtype=np.float32)
    out[0, 0:4, 0] = [320, 320, 64, 32]
    out[0, 4 + 1, 0] = 0.7  # scratch
    detector.run_raw = MethodType(lambda self, inputs: [out], detector)
    data = make_image(800, 600)
    from photo import inspect_photo

    res = detector.detect(inspect_photo(data), data)
    assert res.status == "ok"
    assert len(res.findings) == 1 and res.findings[0].label == "scratch"
    assert res.model.id == DAMAGE_MODEL_INT8_CONFIG.model_id


def test_yolo_damage_detector_no_findings_is_ok_empty_list():
    detector = YoloDamageDetector(DAMAGE_MODEL_INT8_CONFIG)
    out = np.zeros((1, 10, 8400), dtype=np.float32)
    detector.run_raw = MethodType(lambda self, inputs: [out], detector)
    data = make_image(800, 600)
    from photo import inspect_photo

    res = detector.detect(inspect_photo(data), data)
    assert res.status == "ok"
    assert res.findings == []
    assert res.repair_cost is None


def test_yolo_seg_detector_detect_with_synthetic_outputs():
    detector = YoloSegDetector(CARDDS_SEG_INT8_CONFIG)
    out0, prototypes = _seg_outputs()
    detector.run_raw = MethodType(lambda self, inputs: [out0, prototypes], detector)
    data = make_image(800, 600)
    from photo import inspect_photo

    res = detector.detect(inspect_photo(data), data)
    assert res.status == "ok"
    assert len(res.findings) == 1 and res.findings[0].label == "dent"
    assert res.model.id == CARDDS_SEG_INT8_CONFIG.model_id


def test_yolo_seg_detector_missing_outputs_raises():
    detector = YoloSegDetector(CARDDS_SEG_INT8_CONFIG)
    detector.run_raw = MethodType(
        lambda self, inputs: [np.zeros((1, 42, 10), dtype=np.float32)], detector
    )
    data = make_image(800, 600)
    with pytest.raises(DetectorUnavailable) as exc:
        detector.detect(photo=None, image_bytes=data)
    assert "unexpected_outputs_count" in str(exc.value)


def test_workflow_maps_detector_unavailable_to_contract_status():
    from detector import DetectionResult, DetectorUnavailable
    from schemas import PhotoInfo
    from workflow import build_graph

    class FailingDetector:
        name = "failing"

        def detect(self, photo, image_bytes):
            raise DetectorUnavailable("model_file_missing")

    data = make_image(800, 600)
    info = PhotoInfo(format="JPEG", width=800, height=600, bytes=len(data))
    from photo import inspect_photo

    info = inspect_photo(data)
    graph = build_graph(FailingDetector())
    state = graph.invoke({"photo": info, "image_bytes": data})
    assert state["status"] == "detector_unavailable"
    assert state["findings"] is None
    assert "detector_error:model_file_missing" in state["warnings"]
