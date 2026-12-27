from types import SimpleNamespace

import numpy as np
import pytest

from detector import DetectionResult, DetectorUnavailable, default_detector
from fusion_detector import (
    Detection,
    FusionConfig,
    FusionDetector,
    FusionEngine,
    box_iou,
    draw_fusion_debug,
    mask_in_box_ratio,
    mask_iou,
    spatial_match,
    strategy_config,
)
from model_registry import DAMAGE_MODEL_INT8_CONFIG
from schemas import Finding, ModelInfo, PhotoInfo
from segmentation_detector import Segment
from workflow import assess_photo, build_graph


def det(
    model="yolo11_int8",
    label="dent",
    confidence=0.8,
    bbox=(10.0, 10.0, 110.0, 110.0),
    *,
    mask=None,
    source_index=0,
    model_id=None,
):
    return Detection(
        model=model,
        model_id=model_id or f"id:{model}",
        model_version="v1",
        label=label,
        class_id=0 if label == "dent" else 1,
        confidence=confidence,
        bbox=bbox,
        mask=mask,
        source_index=source_index,
    )


def test_matching_boxes_merge_and_nonmatching_stay_separate():
    cfg = strategy_config("D", flag_single_model=False)
    engine = FusionEngine()
    a = det("yolo11_int8", "dent", 0.8, (10, 10, 110, 110))
    b = det("yolo11_fp16", "dent", 0.7, (12, 12, 108, 108))
    far = det("yolo11_int8", "dent", 0.6, (300, 300, 400, 400))
    out = engine.fuse(
        {"yolo11_int8": [a, far], "yolo11_fp16": [b], "cardd_seg_int8": []}, cfg
    )
    assert len(out.fused) == 2
    merged = [f for f in out.fused if f.supporting_models == ["yolo11_int8", "yolo11_fp16"]]
    assert len(merged) == 1
    assert len(merged[0].sources) == 2
    # Original confidences and model ids are preserved.
    assert sorted(s.confidence for s in merged[0].sources) == [0.7, 0.8]
    assert {s.model_id for s in merged[0].sources} == {"id:yolo11_int8", "id:yolo11_fp16"}
    assert merged[0].is_calibrated_probability is False
    assert any("confirmed_by_models" in r for r in merged[0].reasons)


def test_conflicting_classes_resolve_winner_and_flag_close_conflict():
    engine = FusionEngine()
    cfg = strategy_config("D", flag_single_model=False)
    # Clear winner: dent 0.9 vs scratch 0.4.
    out = engine.fuse(
        {
            "yolo11_int8": [det("yolo11_int8", "dent", 0.9)],
            "cardd_seg_int8": [det("cardd_seg_int8", "scratch", 0.4)],
            "yolo11_fp16": [],
        },
        cfg,
    )
    assert len(out.fused) == 1 and out.fused[0].label == "dent"
    assert out.fused[0].status == "accepted"
    assert any(r.reason == "conflicting_class_lost_to:dent" for r in out.rejected)

    # Close conflict: marked ambiguous with explicit reason.
    out2 = engine.fuse(
        {
            "yolo11_int8": [det("yolo11_int8", "dent", 0.80)],
            "cardd_seg_int8": [det("cardd_seg_int8", "scratch", 0.76)],
            "yolo11_fp16": [],
        },
        cfg,
    )
    assert len(out2.fused) == 1
    assert out2.fused[0].status == "ambiguous"
    assert any("close_class_conflict" in r for r in out2.fused[0].reasons)
    assert any("ambiguous_findings_need_review:1" == w for w in out2.warnings)


def test_duplicate_elimination_and_original_provenance():
    engine = FusionEngine()
    cfg = strategy_config("D", flag_single_model=False)
    raw = [
        det("yolo11_int8", "scratch", 0.9, source_index=0),
        det("yolo11_int8", "scratch", 0.8, (11, 11, 109, 109), source_index=1),
        det("yolo11_fp16", "scratch", 0.7, (12, 12, 108, 108), source_index=2),
    ]
    out = engine.fuse(
        {"yolo11_int8": raw[:2], "yolo11_fp16": raw[2:], "cardd_seg_int8": []}, cfg
    )
    assert len(out.fused) == 1
    assert out.fused[0].supporting_models == ["yolo11_int8", "yolo11_fp16"]
    assert len(out.fused[0].sources) == 2
    assert any(r.reason == "duplicate_within_model_or_cluster" for r in out.rejected)


def test_thresholds_filter_and_class_weights_change_score():
    cfg = strategy_config(
        "C",
        weights={
            "yolo11_int8": {"dent": 3.0, "scratch": 1.0, "crack": 1.0},
            "yolo11_fp16": {"dent": 1.0, "scratch": 1.0, "crack": 1.0},
        },
        flag_single_model=False,
    )
    engine = FusionEngine()
    low = det("yolo11_fp16", "dent", 0.08, (10, 10, 100, 100))  # below 0.10
    a = det("yolo11_int8", "dent", 0.8, (200, 200, 300, 300))
    b = det("yolo11_fp16", "dent", 0.4, (202, 202, 298, 298))
    out = engine.fuse({"yolo11_int8": [a], "yolo11_fp16": [low, b]}, cfg)
    assert any(r.reason == "below_model_class_threshold" for r in out.rejected)
    assert len(out.fused) == 1
    # weighted mean = (3*0.8 + 1*0.4)/4 = 0.70, times agreement bonus 1.1
    assert out.fused[0].weighted_mean_confidence == pytest.approx(0.70)
    assert out.fused[0].confidence == pytest.approx(0.77)
    # lamp_broken threshold 0.6 is enforced even if raw input contains 0.5.
    lamp = det("yolo11_int8", "lamp_broken", 0.5, (400, 400, 450, 450))
    out2 = engine.fuse({"yolo11_int8": [lamp], "yolo11_fp16": []}, cfg)
    assert out2.fused == []
    assert any(r.reason == "below_model_class_threshold" for r in out2.rejected)


def test_confirmation_strategy_requires_second_model():
    cfg = strategy_config("B")
    engine = FusionEngine()
    unconfirmed = det("yolo11_int8", "dent", 0.8)
    out = engine.fuse({"yolo11_int8": [unconfirmed], "cardd_seg_int8": []}, cfg)
    assert out.fused == []
    assert any(r.reason == "unconfirmed_by_multiple_models" for r in out.rejected)

    confirmed = det("cardd_seg_int8", "dent", 0.6, (12, 12, 108, 108))
    out2 = engine.fuse(
        {"yolo11_int8": [unconfirmed], "cardd_seg_int8": [confirmed]}, cfg
    )
    assert len(out2.fused) == 1
    assert out2.fused[0].supporting_models == ["yolo11_int8", "cardd_seg_int8"]


def test_masks_are_used_for_spatial_association_and_preserved():
    cfg = strategy_config("D")
    mask = np.zeros((100, 100), dtype=bool)
    mask[30:70, 30:70] = True
    a = det("cardd_seg_int8", "dent", 0.8, (20, 20, 80, 80), mask=mask)
    # Box largely overlaps the mask region but has a modest box IoU.
    b = det("yolo11_int8", "dent", 0.7, (0, 20, 70, 90))
    matched, score, basis = spatial_match(a, b, cfg)
    assert matched and basis == "mask_in_box"
    assert score == pytest.approx(mask_in_box_ratio(mask, b.bbox))
    out = FusionEngine().fuse(
        {"yolo11_int8": [b], "cardd_seg_int8": [a], "yolo11_fp16": []}, cfg
    )
    assert len(out.fused) == 1
    assert out.fused[0].mask is not None
    assert out.fused[0].mask.sum() == mask.sum()
    assert any(s.mask is not None for s in out.fused[0].sources)
    assert next(s for s in out.fused[0].sources if s.model == "cardd_seg_int8").mask is not None

    # Mask-vs-mask IoU is used when both detections carry masks.
    other = mask.copy()
    other[:50, :50] = False
    a2 = det("yolo11_int8", "dent", 0.7, (20, 20, 80, 80), mask=other)
    _, score2, basis2 = spatial_match(a, a2, cfg)
    assert basis2 == "mask_iou"
    assert score2 == pytest.approx(mask_iou(mask, other))


def test_model_unavailable_degrades_to_partial_results_and_all_down_raises():
    class FakeModel:
        def __init__(self, findings=None, fail=None, config=None):
            self.findings = findings or []
            self.fail = fail
            self.config = config or SimpleNamespace(model_id="fake", version="v1")

        def detect(self, photo, image_bytes):
            if self.fail:
                raise DetectorUnavailable(self.fail)
            return DetectionResult(status="ok", findings=self.findings)

    class FakeSegModel:
        config = SimpleNamespace(model_id="fake-seg", version="v1")

        def __init__(self, segments=None, fail=None):
            self.segments = segments or []
            self.fail = fail

        def analyze(self, image_bytes):
            if self.fail:
                raise DetectorUnavailable(self.fail)
            return SimpleNamespace(segments=self.segments)

    finding = Finding(
        class_id=0, label="dent", damage_type="dent", confidence=0.8,
        bbox_xyxy=[10, 10, 100, 100],
    )
    cfg = strategy_config("D", flag_single_model=False)
    detector = FusionDetector(
        cfg,
        models={
            "yolo11_int8": FakeModel([finding]),
            "yolo11_fp16": FakeModel(fail="model_file_missing"),
            "cardd_seg_int8": FakeSegModel(fail="model_file_missing"),
        },
    )
    analysis = detector.analyze(b"img")
    assert analysis.used_fallback is True
    assert analysis.called_models == ["yolo11_int8", "yolo11_fp16", "cardd_seg_int8"]
    assert len(analysis.output.findings) == 1
    assert any("partial_results_model_unavailable" in w for w in analysis.output.warnings)
    assert detector.detect(None, b"img").repair_cost is None

    # Strategy B degrades when the confirming model is unavailable instead of
    # silently dropping every primary detection.
    det_b = FusionDetector(
        strategy_config("B"),
        models={
            "yolo11_int8": FakeModel([finding]),
            "cardd_seg_int8": FakeSegModel(fail="model_file_missing"),
        },
    )
    out_b = det_b.analyze(b"img").output
    assert len(out_b.findings) == 1
    assert out_b.fused[0].status == "ambiguous"
    assert any("confirmation_model_unavailable" in w for w in out_b.warnings)

    # All models unavailable -> honest DetectorUnavailable.
    all_down = FusionDetector(
        strategy_config("D"),
        models={
            "yolo11_int8": FakeModel(fail="model_file_missing"),
            "yolo11_fp16": FakeModel(fail="model_file_missing"),
            "cardd_seg_int8": FakeSegModel(fail="model_file_missing"),
        },
    )
    with pytest.raises(DetectorUnavailable):
        all_down.detect(None, b"img")


def test_empty_results_are_ok_but_do_not_prove_no_damage():
    engine = FusionEngine()
    out = engine.fuse(
        {"yolo11_int8": [], "yolo11_fp16": [], "cardd_seg_int8": []},
        strategy_config("D"),
    )
    assert out.findings == []
    assert "absence_of_findings_is_not_proof_of_no_damage" in out.warnings
    assert "fusion_scores_are_not_calibrated_probabilities" in out.warnings


def test_fusion_engine_is_deterministic():
    cfg = strategy_config("D")
    dets = {
        "yolo11_int8": [
            det("yolo11_int8", "dent", 0.75, (10, 10, 110, 110), source_index=0),
            det("yolo11_int8", "scratch", 0.55, (12, 12, 110, 110), source_index=1),
        ],
        "yolo11_fp16": [
            det("yolo11_fp16", "dent", 0.78, (11, 11, 109, 109), source_index=0),
        ],
        "cardd_seg_int8": [
            det("cardd_seg_int8", "dent", 0.70, (9, 9, 111, 111), source_index=0),
        ],
    }
    engine = FusionEngine()
    first = engine.fuse(dets, cfg).to_dict()
    second = engine.fuse(dets, cfg).to_dict()
    assert first == second


def test_wbf_strategy_fuses_boxes_and_penalizes_single_model_support():
    cfg = strategy_config("F")
    engine = FusionEngine()
    a = det("yolo11_int8", "dent", 0.9, (100, 100, 200, 200))
    b = det("yolo11_fp16", "dent", 0.8, (102, 102, 202, 202))
    single = det("yolo11_int8", "scratch", 0.45, (400, 400, 480, 480))
    out = engine.fuse(
        {"yolo11_int8": [a, single], "yolo11_fp16": [b], "cardd_seg_int8": []}, cfg
    )
    wbf = [f for f in out.fused if f.algorithm == "wbf"]
    assert len(wbf) == 2
    dent = next(f for f in wbf if f.label == "dent")
    scratch = next(f for f in wbf if f.label == "scratch")
    assert dent.supporting_models == ["yolo11_int8", "yolo11_fp16"]
    assert dent.confidence == pytest.approx(((0.9 + 0.8) / 2) * 2 / 3)
    assert scratch.supporting_models == ["yolo11_int8"]
    assert scratch.confidence == pytest.approx(0.45 / 3)
    assert scratch.confidence < dent.confidence


def test_fusion_detector_api_compatibility_and_status_contract():
    class FakeModel:
        config = SimpleNamespace(model_id="fake", version="v1")

        def detect(self, photo, image_bytes):
            return DetectionResult(
                status="ok",
                findings=[
                    Finding(
                        class_id=0,
                        label="dent",
                        damage_type="dent",
                        confidence=0.8,
                        bbox_xyxy=[10, 10, 100, 100],
                    )
                ],
            )

    class FakeSegModel:
        config = SimpleNamespace(model_id="fake-seg", version="v1")

        def analyze(self, image_bytes):
            mask = np.zeros((600, 800), dtype=bool)
            mask[10:100, 10:100] = True
            seg = Segment(
                finding=Finding(
                    class_id=0, label="dent", damage_type="dent", confidence=0.7,
                    bbox_xyxy=[12, 12, 98, 98],
                ),
                mask=mask,
            )
            return SimpleNamespace(segments=[seg])

    detector = FusionDetector(
        strategy_config("D", flag_single_model=False),
        models={
            "yolo11_int8": FakeModel(),
            "yolo11_fp16": FakeModel(),
            "cardd_seg_int8": FakeSegModel(),
        },
    )
    photo = PhotoInfo(format="JPEG", width=800, height=600, bytes=100)
    result = detector.detect(photo, b"img")
    assert result.status == "ok"
    assert result.repair_cost is None
    assert result.model.id.startswith("fusion:")
    assert all(hasattr(f, "bbox_xyxy") and f.confidence <= 1.0 for f in result.findings)
    assert result.warnings

    state = build_graph(detector).invoke({"photo": photo, "image_bytes": b"img"})
    assert state["status"] == "ok"
    assert state["steps"] == ["quality_gate", "detect"]
    api_result = assess_photo(photo, b"img", detector=detector)
    assert api_result.repair_cost is None
    assert api_result.status == "ok"

    # Workflow maps all-model failure to detector_unavailable without findings.
    all_down = FusionDetector(
        strategy_config("A"),
        models={"yolo11_int8": SimpleNamespace(detect=lambda p, b: (_ for _ in ()).throw(DetectorUnavailable("model_file_missing")))},
    )
    state2 = build_graph(all_down).invoke({"photo": photo, "image_bytes": b"img"})
    assert state2["status"] == "detector_unavailable"
    assert state2["findings"] is None


def test_default_detector_env_routes_to_fusion(monkeypatch):
    monkeypatch.setenv("AVTOBOT_DETECTOR", "fusion")
    detector = default_detector()
    assert detector.name == "fusion"
    assert isinstance(detector, FusionDetector)


def test_cascade_strategy_skips_secondary_models_when_primary_is_clear():
    class FakeModel:
        config = SimpleNamespace(model_id="fake", version="v1")

        def __init__(self, findings):
            self.findings = findings

        def detect(self, photo, image_bytes):
            return DetectionResult(status="ok", findings=self.findings)

    class FakeSegModel:
        config = SimpleNamespace(model_id="fake-seg", version="v1")

        def analyze(self, image_bytes):
            return SimpleNamespace(segments=[])

    clear = Finding(
        class_id=0, label="dent", damage_type="dent", confidence=0.8,
        bbox_xyxy=[10, 10, 100, 100],
    )
    uncertain = Finding(
        class_id=0, label="dent", damage_type="dent", confidence=0.2,
        bbox_xyxy=[10, 10, 100, 100],
    )
    detector_clear = FusionDetector(
        strategy_config("E", flag_single_model=False),
        models={
            "yolo11_int8": FakeModel([clear]),
            "yolo11_fp16": FakeModel([]),
            "cardd_seg_int8": FakeSegModel(),
        },
    )
    analysis_clear = detector_clear.analyze(b"img")
    assert analysis_clear.called_models == ["yolo11_int8"]
    assert len(analysis_clear.output.findings) == 1

    detector_uncertain = FusionDetector(
        strategy_config("E"),
        models={
            "yolo11_int8": FakeModel([uncertain]),
            "yolo11_fp16": FakeModel([]),
            "cardd_seg_int8": FakeSegModel(),
        },
    )
    analysis_uncertain = detector_uncertain.analyze(b"img")
    assert analysis_uncertain.called_models == [
        "yolo11_int8", "yolo11_fp16", "cardd_seg_int8"
    ]
    assert any("cascade_secondary_triggered" in w for w in analysis_uncertain.output.warnings)


def test_draw_fusion_debug_produces_jpeg():
    from io import BytesIO
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (200, 160), "white").save(buf, format="JPEG")
    data = buf.getvalue()
    out = FusionEngine().fuse(
        {
            "yolo11_int8": [det("yolo11_int8", "dent", 0.8, (10, 10, 100, 100))],
            "yolo11_fp16": [det("yolo11_fp16", "dent", 0.7, (12, 12, 98, 98))],
            "cardd_seg_int8": [],
        },
        strategy_config("D", flag_single_model=False),
    )
    rendered = draw_fusion_debug(data, out, title="unit")
    assert rendered[:2] == b"\xff\xd8"
    with Image.open(BytesIO(rendered)) as img:
        assert img.width == 200 and img.height > 160
