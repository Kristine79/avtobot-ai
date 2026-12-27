import hashlib
import threading

import numpy as np

from detector import DetectorUnavailable, NoopDetector, OnnxDetector
from model_registry import DAMAGE_MODEL_CANDIDATE_CONFIG, MINIMAL_FIXTURE_CONFIG


def test_fixture_config_exists_and_hash_matches():
    cfg = MINIMAL_FIXTURE_CONFIG
    assert cfg.is_present
    data = cfg.model_path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == cfg.sha256
    assert cfg.purpose == "fixture"
    assert cfg.is_damage_model is False


def test_noop_detector_never_fabricates_findings():
    result = NoopDetector().detect(photo=None, image_bytes=b"fake")
    assert result.status == "detector_unavailable"
    assert result.findings is None
    assert result.repair_cost is None
    assert result.warnings == ["no_cv_model_connected"]


def test_onnx_detector_lazy_init_and_session_reuse():
    detector = OnnxDetector(MINIMAL_FIXTURE_CONFIG, max_concurrent_runs=1)
    assert detector.is_ready is False
    detector.warmup()
    assert detector.is_ready is True
    first = detector._session
    detector.warmup()
    assert detector._session is first


def test_onnx_detector_probe_executes_graph():
    detector = OnnxDetector(MINIMAL_FIXTURE_CONFIG, max_concurrent_runs=1)
    probe = detector.probe()
    assert probe["model_id"] == "avtobot-minimal-graph-fixture"
    assert probe["input_name"] == "input"
    assert probe["input_shape"] == [1, 3, 32, 32]
    assert probe["output_shapes"] == [[1, 3, 32, 32]]
    assert probe["output_dtypes"] == ["float32"]


def test_onnx_detector_run_raw_returns_relu_output():
    detector = OnnxDetector(MINIMAL_FIXTURE_CONFIG, max_concurrent_runs=1)
    inp = np.full((1, 3, 32, 32), -1.5, dtype=np.float32)
    inp[0, 0, 0, 0] = 2.0
    out = detector.run_raw({"input": inp})[0]
    assert out.shape == (1, 3, 32, 32)
    assert out.dtype == np.float32
    assert float(out.min()) >= 0.0
    assert float(out[0, 0, 0, 0]) == 2.0


def test_onnx_fixture_detector_does_not_claim_damage_detection():
    detector = OnnxDetector(MINIMAL_FIXTURE_CONFIG, max_concurrent_runs=1)
    result = detector.detect(photo=None, image_bytes=b"img")
    assert result.status == "detector_unavailable"
    assert result.findings is None
    assert result.repair_cost is None
    assert "no_cv_model_connected" in result.warnings


def test_sha256_mismatch_is_rejected():
    bad = MINIMAL_FIXTURE_CONFIG.__class__(
        **{**MINIMAL_FIXTURE_CONFIG.__dict__, "sha256": "0" * 64}
    )
    detector = OnnxDetector(bad)
    try:
        detector.warmup()
        assert False, "expected DetectorUnavailable"
    except DetectorUnavailable as e:
        assert str(e) == "model_sha256_mismatch"


def test_missing_model_is_rejected():
    bad = MINIMAL_FIXTURE_CONFIG.__class__(
        **{
            **MINIMAL_FIXTURE_CONFIG.__dict__,
            "model_path": MINIMAL_FIXTURE_CONFIG.model_path.with_name("missing.onnx"),
        }
    )
    detector = OnnxDetector(bad)
    try:
        detector.warmup()
        assert False, "expected DetectorUnavailable"
    except DetectorUnavailable as e:
        assert str(e) == "model_file_missing"


def test_concurrent_runs_are_bounded():
    detector = OnnxDetector(MINIMAL_FIXTURE_CONFIG, max_concurrent_runs=1)
    detector.warmup()
    entered = threading.Event()
    release = threading.Event()
    results = {}

    real_run = detector._session.run

    def guarded_run(*args, **kwargs):
        entered.set()
        release.wait(timeout=2)
        return real_run(*args, **kwargs)

    detector._session.run = guarded_run

    def worker():
        results["out"] = detector.probe()["output_shapes"]

    t = threading.Thread(target=worker)
    t.start()
    assert entered.wait(timeout=2)

    done = threading.Event()

    def worker2():
        detector.probe()
        done.set()

    t2 = threading.Thread(target=worker2)
    t2.start()
    assert not done.wait(timeout=0.2)
    release.set()
    t.join(timeout=2)
    t2.join(timeout=2)
    assert done.is_set()
    assert results["out"] == [[1, 3, 32, 32]]


def test_damage_model_config_is_pinned_and_not_default():
    # P0.3.3: model downloaded for research prototype after provenance/license review.
    # Default detector remains Noop unless explicitly enabled by env.
    from detector import NoopDetector, default_detector

    assert DAMAGE_MODEL_CANDIDATE_CONFIG.purpose == "damage_detection"
    assert DAMAGE_MODEL_CANDIDATE_CONFIG.sha256 == "8ce4fd14a2bdfde54dda0aab3ebc1f8b58e23ce1f5d6429337e4675338b4e75c"
    assert DAMAGE_MODEL_CANDIDATE_CONFIG.is_present is True
    assert isinstance(default_detector(), NoopDetector)

