"""P0.9 regression tests: benchmark metrics correction (denominators, abstention,
selective vs end-to-end), strategy F invariance and fake-GT exclusion."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import multimodal_benchmark as bench


def _annotations():
    return {
        "_meta": {"fusion_strategy": "C"},
        "images": {
            "dmg1": {"damage_present": True, "damages": [{"id": "d1", "description": "x", "acceptable_damage_types": ["dent"], "expected_part_groups": ["hood"]}]},
            "dmg2": {"damage_present": True, "damages": [{"id": "d2", "description": "y", "acceptable_damage_types": ["scratch"], "expected_part_groups": ["front_bumper"]}]},
            "clean1": {"damage_present": False, "damages": []},
        },
    }


def _rec(image_id, predicted_present, uncertain=False):
    return {
        "image_id": image_id,
        "analysis": {"damage_present": "uncertain"} if uncertain else {"damage_present": "yes" if predicted_present else "no"},
        "predicted_damage_present": None if uncertain else predicted_present,
        "predicted_damages": [],
        "error_kind": None,
        "uncertainty": {"damage_present": "uncertain"} if uncertain else {"damage_present": "yes" if predicted_present else "no"},
    }


def _metrics(per_image):
    return bench.evaluate_prediction_records(
        _annotations(),
        per_image,
        mode="B",
        provider="test",
        model_id="test",
        is_mock=True,
        latency_values=[],
        api_requests=0,
        api_calls=0,
        tokens=None,
        valid_json_rate=None,
        valid_schema_rate=None,
        accounting=None,
        split="dev",
    )


def test_abstention_on_damaged_image_counts_as_e2e_miss_not_success():
    m = _metrics([
        _rec("dmg1", True),
        _rec("dmg2", None, uncertain=True),   # abstain on damaged
        _rec("clean1", False),
    ])
    cov = m["coverage"]
    assert cov["total_images"] == 3
    assert cov["valid_images"] == 3
    assert cov["binary_scored"] == 2
    assert cov["abstained"] == 1
    assert cov["abstained_damaged"] == 1
    assert cov["abstained_clean"] == 0
    assert cov["coverage"] == pytest.approx(2 / 3, rel=1e-3)
    # selective: abstained excluded from both numerator and denominator
    sel = m["image_level_selective"]
    assert sel["TP"] == 1 and sel["FN"] == 0
    assert sel["selective_recall"] == 1.0  # looks perfect but hides the abstention
    # end-to-end: abstention is never a successful detection
    e2e = m["image_level_end_to_end"]
    assert e2e["TP"] == 1 and e2e["FN"] == 1  # abstained damaged -> FN
    assert e2e["damage_detection_recall"] == 0.5
    assert e2e["denominator_damaged_images"] == 2
    assert e2e["denominator_clean_images"] == 1


def test_abstention_on_clean_image_is_not_treated_as_clean_success():
    m = _metrics([
        _rec("dmg1", True),
        _rec("dmg2", True),
        _rec("clean1", None, uncertain=True),  # abstain on clean
    ])
    cov = m["coverage"]
    assert cov["abstained_clean"] == 1
    assert cov["abstained_damaged"] == 0
    e2e = m["image_level_end_to_end"]
    # no positive claim on clean image -> no false alarm, but abstention is
    # reported separately rather than celebrated as correct "clean" detection
    assert e2e["FP"] == 0 and e2e["TN"] == 1
    assert e2e["false_positive_rate"] == 0.0
    assert cov["abstained"] == 1  # still surfaced as abstention
    assert "abstain_counts_as_no_damage_reported" in e2e["abstention_policy"]


def test_same_denominators_across_modes_end_to_end():
    # mode A style: no abstention possible
    recs_a = [
        {"image_id": "dmg1", "predicted_damage_present": True, "predicted_damages": [], "scoring": None},
        {"image_id": "dmg2", "predicted_damage_present": True, "predicted_damages": [], "scoring": None},
        {"image_id": "clean1", "predicted_damage_present": False, "predicted_damages": [], "scoring": None},
    ]
    m_a = bench.evaluate_prediction_records(
        _annotations(), recs_a, mode="A", provider="cv", model_id="cv", is_mock=False,
        latency_values=[], api_requests=0, api_calls=0, tokens=None,
        valid_json_rate=None, valid_schema_rate=None, accounting=None, split="dev",
    )
    # mode B style: one abstention
    m_b = _metrics([_rec("dmg1", True), _rec("dmg2", None, uncertain=True), _rec("clean1", False)])
    e_a = m_a["image_level_end_to_end"]
    e_b = m_b["image_level_end_to_end"]
    assert e_a["images_scored"] == e_b["images_scored"] == 3
    assert e_a["denominator_damaged_images"] == e_b["denominator_damaged_images"] == 2
    assert e_a["denominator_clean_images"] == e_b["denominator_clean_images"] == 1
    # selective denominators legitimately differ
    assert m_a["coverage"]["binary_scored"] == 3
    assert m_b["coverage"]["binary_scored"] == 2


def test_metrics_arithmetic_identities():
    m = _metrics([
        _rec("dmg1", True),
        _rec("dmg2", None, uncertain=True),
        _rec("clean1", True),  # false positive on clean
    ])
    cov = m["coverage"]
    assert cov["binary_scored"] + cov["abstained"] == cov["valid_images"]
    assert cov["abstained"] == cov["abstained_damaged"] + cov["abstained_clean"]
    assert cov["valid_images"] + cov["failed_or_invalid"] == cov["total_images"]
    sel = m["image_level_selective"]
    assert sel["TP"] + sel["FP"] + sel["TN"] + sel["FN"] == cov["binary_scored"]
    e2e = m["image_level_end_to_end"]
    assert e2e["TP"] + e2e["FP"] + e2e["TN"] + e2e["FN"] == cov["valid_images"]
    # legacy image_level block still present and consistent with selective
    il = m["image_level"]
    assert il["TP"] == sel["TP"] and il["precision"] == sel["selective_precision"]
    assert il["semantics"] == "selective_metrics_abstained_images_excluded"


# --- Strategy F invariance on the real dev14 data (offline, cached) ---------


@pytest.mark.skipif(
    not (ROOT / "eval_results_multimodal" / "p08_offline" / "results.json").is_file(),
    reason="p08 offline results not available",
)
def test_strategy_f_unchanged_on_dev14():
    from run_p08_offline import eval_mode_f

    annotations = bench.load_dev_annotations()
    rows = bench.load_rows()
    f_all = eval_mode_f(annotations, rows, include_statuses=None, label="all_claims")
    summary = f_all["metrics"]["p08_fusion"]["fusion_summary"]
    # Constants frozen from the stored P0.8 report/summary (2026-12-27).
    assert summary["claims_total"] == 38
    assert summary["status_counts"] == {"uncertain": 32, "confirmed": 6}
    assert summary["conflict_count"] == 15
    assert summary["claims_with_cv_and_llm"] == 21
    assert summary["claims_cv_only"] == 12
    assert summary["claims_llm_only"] == 5
    # F abstains exactly on the same single damaged image as in P0.8
    cov = f_all["metrics"]["coverage"]
    assert cov["abstained"] == 1
    assert cov["abstained_damaged"] == 1
    assert cov["abstained_clean"] == 0


# --- Fake ground truth exclusion --------------------------------------------


def test_fake_ground_truth_rejected_by_validator():
    fake = {
        "_meta": {"status": "manually_verified", "fake_test": True},
        "images": {
            "x": {
                "annotation_status": "manually_verified",
                "damage_present": False,
                "damages": [],
            }
        },
    }
    problems = bench.validate_final_annotations(fake)
    assert any("fake_test_artifact_not_allowed" in p for p in problems)


def test_dev_annotations_are_not_fake_artifacts():
    dev = bench.load_dev_annotations()
    meta = dev.get("_meta") or {}
    assert not meta.get("fake_test")
    assert meta.get("artifact_kind") != "fake_test"
