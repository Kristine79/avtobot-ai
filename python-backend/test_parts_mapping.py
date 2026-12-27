from io import BytesIO
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from cv_pipeline import FullCvPipelineDetector
from damage_mapper import (
    DamagePartMapping,
    MappingConfig,
    map_damage_to_parts,
    compute_overlap,
    draw_damage_mapping_debug,
)
from detector import DetectionResult, DetectorUnavailable, default_detector
from fusion_detector import (
    FusedDetection,
    FusionOutput,
    default_fusion_config,
    strategy_config,
)
from model_registry import CAR_PARTS_SEG_CONFIG
from parts_detector import (
    PART_CATALOG,
    PartDetection,
    PartsDetector,
    decode_parts_output,
    get_part_class,
    letterbox_parts,
    normalize_part_label,
    parts_catalog_dicts,
)
from schemas import AssessmentResult, PhotoInfo
from workflow import assess_photo, build_graph

PART_LABELS = [p.label for p in PART_CATALOG]


def make_image(width=800, height=600, color="white"):
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG")
    return buf.getvalue()


def make_part(label="front_bumper", confidence=0.9, bbox=(0, 0, 100, 100), mask=None, shape=(100, 100)):
    info = normalize_part_label(label)
    if mask is None:
        mask = np.zeros(shape, dtype=bool)
        x1, y1, x2, y2 = [int(v) for v in bbox]
        mask[max(0, y1):min(shape[0], y2), max(0, x1):min(shape[1], x2)] = True
    return PartDetection(
        class_id=info.class_id,
        label=info.label,
        canonical_id=info.canonical_id,
        name_en=info.name_en,
        name_ru=info.name_ru,
        side=info.side,
        is_car_part=info.is_car_part,
        confidence=confidence,
        bbox_xyxy=tuple(float(v) for v in bbox),
        mask=mask,
    )


def make_damage_mask(shape, boxes):
    """boxes list of (x1,y1,x2,y2) in mask coords for multi-part damage."""
    mask = np.zeros(shape, dtype=bool)
    for x1, y1, x2, y2 in boxes:
        mask[y1:y2, x1:x2] = True
    return mask


def _parts_outputs(box_cx=320, box_cy=240, box_w=100, box_h=100, score=0.9, cls=8):
    out0 = np.zeros((1, 59, 10), dtype=np.float32)
    out0[0, 0, 0] = box_cx
    out0[0, 1, 0] = box_cy
    out0[0, 2, 0] = box_w
    out0[0, 3, 0] = box_h
    out0[0, 4 + cls, 0] = score
    out0[0, 4 + 23, 0] = 2.0
    prototypes = np.zeros((1, 32, 120, 160), dtype=np.float32)
    prototypes[0, 0, :, :] = 1.0
    return out0, prototypes


def test_parts_output_decode_and_mask_restoration_original_coordinates():
    img = Image.new("RGB", (800, 600), "white")
    arr, meta = letterbox_parts(img, max_side=640)
    assert arr.shape == (1, 3, 480, 640)
    assert meta.input_width == 640 and meta.input_height == 480
    out0, prototypes = _parts_outputs(cls=8)
    parts = decode_parts_output(out0, prototypes, meta, PART_LABELS, 0.25, 0.45)
    assert len(parts) == 1
    p = parts[0]
    assert p.label == "front_bumper" and p.name_ru == "передний бампер"
    assert p.confidence == pytest.approx(0.9)
    assert p.mask.shape == (600, 800) and p.mask.dtype == bool and p.mask.any()
    # letterbox 800x600 -> 640x480 scale 0.8, no padding
    assert p.bbox_xyxy == pytest.approx((337.5, 237.5, 462.5, 362.5))


def test_parts_decode_transposed_layout_and_rejects_bad_tensors():
    img = Image.new("RGB", (640, 480), "white")
    _, meta = letterbox_parts(img, max_side=640)
    out0, prototypes = _parts_outputs(cls=16, score=0.8)
    parts = decode_parts_output(out0.transpose(0, 2, 1), prototypes, meta, PART_LABELS, 0.25, 0.45)
    assert len(parts) == 1 and parts[0].label == "hood"

    empty = np.zeros((1, 59, 10), dtype=np.float32)
    protos = np.zeros((1, 32, 120, 160), dtype=np.float32)
    assert decode_parts_output(empty, protos, meta, PART_LABELS, 0.25, 0.45) == []
    with pytest.raises(DetectorUnavailable):
        decode_parts_output(np.zeros((1, 58, 10), dtype=np.float32), protos, meta, PART_LABELS, 0.25, 0.45)
    with pytest.raises(DetectorUnavailable):
        decode_parts_output(empty, np.zeros((1, 16, 120, 160), dtype=np.float32), meta, PART_LABELS, 0.25, 0.45)


def test_parts_decode_class_aware_nms_and_unknown_class_rejected():
    img = Image.new("RGB", (640, 480), "white")
    _, meta = letterbox_parts(img, max_side=640)
    out0 = np.zeros((1, 59, 10), dtype=np.float32)
    protos = np.zeros((1, 32, 120, 160), dtype=np.float32)
    # Two overlapping boxes of same class -> class-aware NMS keeps one.
    for i, score in enumerate([0.9, 0.8]):
        out0[0, 0:4, i] = [320, 240, 100, 100]
        out0[0, 4 + 8, i] = score  # front_bumper
    out0[0, 4 + 16, 2] = 0.85  # hood overlapping other class -> kept
    out0[0, 0:4, 2] = [320, 240, 100, 100]
    parts = decode_parts_output(out0, protos, meta, PART_LABELS, 0.25, 0.45)
    assert sorted(p.label for p in parts) == ["front_bumper", "hood"]
    unknown_out = out0.copy()
    unknown_out[0, 4 + 22, 3] = 0.9  # last class mapped to an invented label
    unknown_out[0, 0:4, 3] = [320, 240, 50, 50]
    with pytest.raises(DetectorUnavailable):
        decode_parts_output(unknown_out, protos, meta, PART_LABELS[:22] + ["invented_part"], 0.25, 0.45)


def test_part_catalog_normalization_and_side_is_model_label_only():
    assert len(PART_CATALOG) == 23
    info = normalize_part_label("front_left_door")
    assert info.name_ru == "передняя левая дверь" and info.side == "left"
    assert normalize_part_label("Front-Right-Light").label == "front_right_light"
    assert normalize_part_label("object").is_car_part is False
    # Generic class must not be given left/right side from bbox position.
    assert get_part_class("front_door").side == "unspecified"
    with pytest.raises(ValueError):
        normalize_part_label("sunroof_not_in_model")
    catalog = parts_catalog_dicts()
    assert {c["label"] for c in catalog} == set(PART_LABELS)
    assert all("name_ru" in c and c["name_ru"] for c in catalog)


def test_parts_detector_lazy_session_missing_model_and_errors():
    detector = PartsDetector()
    assert detector.is_ready is False
    detector.warmup()
    assert detector.is_ready is True
    first = detector._session
    detector.warmup()
    assert detector._session is first

    missing_cfg = CAR_PARTS_SEG_CONFIG.__class__(
        **{
            **CAR_PARTS_SEG_CONFIG.__dict__,
            "model_path": CAR_PARTS_SEG_CONFIG.model_path.with_name("no_such_parts.onnx"),
        }
    )
    with pytest.raises(DetectorUnavailable) as exc:
        PartsDetector(missing_cfg).warmup()
    assert str(exc.value) == "model_file_missing"

    bad_cfg = CAR_PARTS_SEG_CONFIG.__class__(
        **{**CAR_PARTS_SEG_CONFIG.__dict__, "sha256": "0" * 64}
    )
    with pytest.raises(DetectorUnavailable) as exc2:
        PartsDetector(bad_cfg).warmup()
    assert str(exc2.value) == "model_sha256_mismatch"

    detector_syn = PartsDetector()
    out0, prototypes = _parts_outputs()
    detector_syn.run_raw = MethodType(lambda self, inputs: [out0, prototypes], detector_syn)
    data = make_image(800, 600)
    res = detector_syn.analyze(data)
    assert len(res.parts) == 1 and res.parts[0].label == "front_bumper"
    assert res.input_shape == [1, 3, 480, 640]

    with pytest.raises(DetectorUnavailable) as exc3:
        detector_syn.analyze(b"not-an-image")
    assert "preprocess_failed" in str(exc3.value)

    def boom(self, inputs):
        raise RuntimeError("onnx boom")

    detector_syn.run_raw = MethodType(boom, detector_syn)
    with pytest.raises(DetectorUnavailable) as exc4:
        detector_syn.analyze(data)
    assert "inference_failed" in str(exc4.value)


def test_damage_mapping_confirmed_with_mask_and_bbox_only_probable():
    part_mask = make_damage_mask((100, 100), [(0, 0, 100, 80)])
    part = make_part("front_bumper", 0.9, (0, 0, 100, 80), part_mask)
    mask = make_damage_mask((100, 100), [(10, 10, 90, 90)])
    region = SimpleNamespace(
        index=0, label="scratch", confidence=0.8,
        bbox_xyxy=(0.0, 0.0, 100.0, 100.0), mask=mask,
    )
    result = map_damage_to_parts([region], [part])
    m = result.mappings[0]
    assert m.status == "confirmed"
    assert m.primary_part_label == "front_bumper"
    assert m.primary_part.damage_mask_inside_part_ratio == pytest.approx(5600 / 6400)
    assert m.primary_part.spatial_basis == "damage_mask+part_mask"
    assert m.needs_review is False

    # Without a damage mask we must not fabricate one: at most probable.
    region_no_mask = SimpleNamespace(
        index=1, label="scratch", confidence=0.8,
        bbox_xyxy=(0.0, 0.0, 100.0, 100.0), mask=None,
    )
    result2 = map_damage_to_parts([region_no_mask], [part])
    m2 = result2.mappings[0]
    assert m2.status == "probable"
    assert m2.primary_part.damage_mask_inside_part_ratio is None
    assert m2.primary_part.spatial_basis == "damage_bbox+part_mask"
    assert m2.needs_review is True
    assert any("bbox_only" in r for r in m2.reasons + m2.primary_part.reasons)


def test_damage_on_junction_of_two_parts_is_ambiguous_with_alternatives():
    # Two adjacent non-overlapping part masks; damage spans both.
    left_mask = make_damage_mask((100, 200), [(0, 0, 100, 100)])
    right_mask = make_damage_mask((100, 200), [(100, 0, 200, 100)])
    p1 = make_part("front_left_door", 0.85, (0, 0, 100, 100), left_mask)
    p2 = make_part("front_right_door", 0.85, (100, 0, 200, 100), right_mask)
    damage_mask = make_damage_mask((100, 200), [(40, 20, 160, 80)])
    region = SimpleNamespace(
        index=0, label="dent", confidence=0.8,
        bbox_xyxy=(40.0, 20.0, 160.0, 80.0), mask=damage_mask,
    )
    result = map_damage_to_parts([region], [p1, p2])
    m = result.mappings[0]
    assert m.status == "ambiguous"
    assert m.needs_review is True
    assert m.primary_part is not None
    assert len(m.alternatives) == 1
    assert {m.primary_part_label, m.alternatives[0].part_label} == {
        "front_left_door", "front_right_door",
    }
    assert any("damage_spans_multiple_parts" in r for r in m.reasons)


def test_multiple_damages_on_multiple_parts_and_no_intersection():
    hood_mask = make_damage_mask((100, 300), [(0, 0, 100, 100)])
    hood = make_part("hood", 0.9, (0, 0, 100, 100), hood_mask)
    door_mask = make_damage_mask((100, 300), [(100, 0, 200, 100)])
    door = make_part("front_door", 0.9, (100, 0, 200, 100), door_mask)
    d1 = SimpleNamespace(
        index=0, label="dent", confidence=0.8,
        bbox_xyxy=(10.0, 10.0, 80.0, 80.0),
        mask=make_damage_mask((100, 300), [(10, 10, 90, 90)]),
    )
    d2 = SimpleNamespace(
        index=1, label="scratch", confidence=0.7,
        bbox_xyxy=(110.0, 10.0, 190.0, 80.0),
        mask=make_damage_mask((100, 300), [(110, 10, 190, 90)]),
    )
    d3 = SimpleNamespace(
        index=2, label="crack", confidence=0.6,
        bbox_xyxy=(250.0, 50.0, 290.0, 90.0),
        mask=make_damage_mask((100, 300), [(250, 50, 290, 90)]),
    )
    result = map_damage_to_parts([d1, d2, d3], [hood, door])
    assert result.mappings[0].status == "confirmed" and result.mappings[0].primary_part_label == "hood"
    assert result.mappings[1].status == "confirmed" and result.mappings[1].primary_part_label == "front_door"
    m3 = result.mappings[2]
    assert m3.status == "unassigned"
    assert m3.primary_part is None and m3.mapping_confidence is None
    assert m3.needs_review is True
    assert any("no_overlapping_recognized_part" in r for r in m3.reasons)
    assert result.unassigned_count == 1


def test_overlapping_parts_conflict_and_part_detector_unavailable():
    # Two overlapping instance masks: conflict / occlusion proxy must surface.
    mask_a = make_damage_mask((100, 100), [(0, 0, 70, 100)])
    mask_b = make_damage_mask((100, 100), [(30, 0, 100, 100)])
    a = make_part("front_door", 0.8, (0, 0, 70, 100), mask_a)
    b = make_part("front_left_door", 0.82, (30, 0, 100, 100), mask_b)
    damage_mask = make_damage_mask((100, 100), [(0, 20, 70, 80)])
    region = SimpleNamespace(
        index=0, label="dent", confidence=0.8,
        bbox_xyxy=(0.0, 20.0, 70.0, 80.0), mask=damage_mask,
    )
    result = map_damage_to_parts([region], [a, b])
    m = result.mappings[0]
    assert m.status == "ambiguous"
    assert m.needs_review is True
    combined_reasons = " ".join(
        m.reasons + ([*m.primary_part.reasons] if m.primary_part else [])
    )
    assert "part_mask_overlaps_another_part" in combined_reasons

    unavailable = map_damage_to_parts([region], None, parts_available=False)
    mu = unavailable.mappings[0]
    assert mu.status == "unavailable" and mu.needs_review is True
    assert unavailable.parts_available is False
    assert "part_detector_unavailable" in unavailable.warnings


def test_overlap_metrics_do_not_fabricate_damage_mask():
    part_mask = make_damage_mask((50, 50), [(10, 10, 40, 40)])
    metrics = compute_overlap(None, (0.0, 0.0, 50.0, 50.0), part_mask, (10.0, 10.0, 40.0, 40.0))
    assert metrics["damage_mask_inside_part_ratio"] is None
    assert metrics["spatial_basis"] == "damage_bbox+part_mask"
    assert metrics["overlap_ratio"] == pytest.approx(900 / 2500)


def _fake_fusion(output: FusionOutput):
    return SimpleNamespace(
        analyze=lambda image_bytes, photo=None: SimpleNamespace(
            output=output, strategy="C"
        )
    )


def _fake_parts(parts):
    class FakeParts:
        def analyze(self, image_bytes):
            return SimpleNamespace(parts=parts)

    return FakeParts()


def test_full_pipeline_api_compatibility_and_partial_failures():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:60, 10:60] = True
    fused = FusedDetection(
        label="dent",
        class_id=0,
        confidence=0.8,
        bbox_xyxy=(10.0, 10.0, 60.0, 60.0),
        sources=[],
        supporting_models=["yolo11_int8", "yolo11_fp16"],
        status="accepted",
        reasons=["confirmed_by_models:yolo11_int8+yolo11_fp16"],
        mask=mask,
    )
    output = FusionOutput(
        fused=[fused], rejected=[], warnings=[], model_status={},
        called_models=["yolo11_int8", "yolo11_fp16"], strategy="C",
    )
    part = make_part("front_bumper", 0.9, (0, 0, 100, 100))
    pipeline = FullCvPipelineDetector(
        fusion_detector=_fake_fusion(output),
        parts_detector=_fake_parts([part]),
    )
    photo = PhotoInfo(format="JPEG", width=800, height=600, bytes=100)
    data = make_image(800, 600)
    res = assess_photo(photo, data, detector=pipeline)
    assert isinstance(res, AssessmentResult)
    assert res.status == "ok"
    assert res.repair_cost is None
    assert res.findings and len(res.findings) == 1
    assert res.parts and res.parts[0].label == "front_bumper"
    assert res.damage_part_mappings and res.damage_part_mappings[0].status == "confirmed"
    assert res.steps == [
        "quality_gate",
        "damage_fusion",
        "car_parts_segmentation",
        "damage_to_part_mapping",
    ]

    # Parts model unavailable: damage findings survive, mappings are unavailable.
    class FailingParts:
        def analyze(self, image_bytes):
            raise DetectorUnavailable("model_file_missing")

    pipeline_no_parts = FullCvPipelineDetector(
        fusion_detector=_fake_fusion(output),
        parts_detector=FailingParts(),
    )
    res2 = assess_photo(photo, data, detector=pipeline_no_parts)
    assert res2.status == "ok"
    assert res2.parts is None
    assert res2.damage_part_mappings[0].status == "unavailable"
    assert any("parts_detector_unavailable" in w for w in res2.warnings)

    # Damage fusion unavailable: honest detector_unavailable, parts may still be reported.
    class FailingFusion:
        def analyze(self, image_bytes, photo=None):
            raise DetectorUnavailable("all_models_unavailable")

    pipeline_no_fusion = FullCvPipelineDetector(
        fusion_detector=FailingFusion(),
        parts_detector=_fake_parts([part]),
    )
    res3 = assess_photo(photo, data, detector=pipeline_no_fusion)
    assert res3.status == "detector_unavailable"
    assert res3.findings is None
    assert res3.damage_part_mappings is None
    assert res3.parts and res3.parts[0].label == "front_bumper"
    assert any("fusion_detector_unavailable" in w for w in res3.warnings)


def test_default_fusion_strategy_is_c_and_cv_pipeline_routing(monkeypatch):
    assert default_fusion_config().strategy == "C"
    # Other strategies remain available via configuration.
    for key in ["A", "B", "C", "D", "E", "F"]:
        assert strategy_config(key).strategy == key
    monkeypatch.setenv("AVTOBOT_DETECTOR", "cv_pipeline")
    detector = default_detector()
    assert detector.name == "cv_pipeline"
    assert isinstance(detector, FullCvPipelineDetector)
    # Legacy modes unchanged.
    monkeypatch.setenv("AVTOBOT_DETECTOR", "")
    assert default_detector().name == "not_configured"


def test_draw_damage_mapping_debug_produces_jpeg():
    data = make_image(200, 160)
    mask = np.zeros((160, 200), dtype=bool)
    mask[20:100, 20:180] = True
    part = make_part("hood", 0.9, (20, 20, 180, 100), mask, shape=(160, 200))
    d_mask = np.zeros((160, 200), dtype=bool)
    d_mask[40:80, 40:120] = True
    region = SimpleNamespace(
        index=0, label="dent", confidence=0.8,
        bbox_xyxy=(40.0, 40.0, 120.0, 80.0), mask=d_mask,
    )
    mapping = map_damage_to_parts([region], [part])
    rendered = draw_damage_mapping_debug(
        data, [part], mapping, damages=[region], title="unit test"
    )
    assert rendered[:2] == b"\xff\xd8"
    with Image.open(BytesIO(rendered)) as img:
        assert img.width == 200 and img.height > 160
