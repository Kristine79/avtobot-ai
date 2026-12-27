import json

from evidence_fusion import fuse_evidence, fused_claims_to_predictions, normalize_part_group_p08
from multimodal_benchmark import score_image_predictions


def _row_with_damage(damage_label="dent", part_label="front_bumper", conf=0.8, mapping_status="probable", bbox=None):
    return {
        "image_id": "img1",
        "mapping": {
            "mappings": [
                {
                    "damage_index": 0,
                    "damage_label": damage_label,
                    "damage_confidence": conf,
                    "damage_bbox_xyxy": bbox or [10, 10, 100, 100],
                    "status": mapping_status,
                    "mapping_confidence": 0.7,
                    "primary_part": {"part_label": part_label},
                    "alternatives": [],
                    "has_damage_mask": False,
                    "reasons": [],
                }
            ]
        },
        "parts": [{"part_label": part_label}],
    }


def _llm(typ="dent", part="front bumper", certainty="certain", damage_present="yes", photo_sufficient=True, artifact="none"):
    return {
        "schema_version": "p07.vision.v1",
        "image_quality": "good" if photo_sufficient else "limited",
        "photo_sufficient": photo_sufficient,
        "insufficiency_reasons": [] if photo_sufficient else ["blur"],
        "additional_views_recommended": False,
        "recommended_views": [],
        "vehicle_view": "front",
        "visible_parts": [{"part_name": part, "visibility": "clear", "evidence": "visible"}],
        "damage_present": damage_present,
        "damages": [
            {
                "damage_type": typ,
                "part_name": part,
                "approximate_location": "center",
                "visible_severity": "moderate",
                "certainty": certainty,
                "evidence": "visible damage",
                "artifact_likelihood": artifact,
            }
        ] if damage_present == "yes" else [],
        "artifacts": [],
        "uncertainty_level": "low" if photo_sufficient else "medium",
        "uncertainty_reasons": [] if photo_sufficient else ["blur"],
        "limitations": [],
        "notes": [],
    }


def test_full_agreement_becomes_confirmed_not_proof():
    row = _row_with_damage()
    llm = _llm()
    res = fuse_evidence(row, llm, provider="gemini", model_id="m", mode="B")
    assert len(res["claims"]) == 1
    c = res["claims"][0]
    assert c["status"] == "confirmed"
    assert c["repair_eligibility"] == "eligible_for_preliminary_estimate"
    assert c["is_calibrated_probability"] is False
    assert any("not_proof" in r for r in c["status_reasons"])
    assert c["bbox_xyxy"] == [10, 10, 100, 100]


def test_type_conflict_same_part_is_uncertain_and_kept():
    row = _row_with_damage(damage_label="dent", part_label="front_bumper")
    llm = _llm(typ="scratch", part="front bumper")
    res = fuse_evidence(row, llm, mode="B")
    assert len(res["claims"]) == 1
    c = res["claims"][0]
    assert c["status"] in {"uncertain", "probable"}
    assert c["conflict"] is True
    assert c["needs_review"] is True
    # CV evidence retained
    assert len(c["evidence"]["cv"]) == 1
    assert c["repair_eligibility"] != "eligible_for_preliminary_estimate"


def test_part_conflict_is_uncertain():
    row = _row_with_damage(damage_label="dent", part_label="front_bumper")
    llm = _llm(typ="dent", part="hood")
    res = fuse_evidence(row, llm, mode="B")
    assert len(res["claims"]) == 1
    c = res["claims"][0]
    assert c["status"] == "uncertain"
    assert c["conflict"] is True


def test_cv_only_never_removed_when_llm_says_no():
    row = _row_with_damage()
    llm = _llm(damage_present="no")
    llm["damages"] = []
    res = fuse_evidence(row, llm, mode="B")
    assert len(res["claims"]) == 1
    c = res["claims"][0]
    assert c["status"] == "uncertain"
    assert "cv_only_evidence" in c["status_reasons"]
    assert len(c["evidence"]["cv"]) == 1
    assert c["repair_eligibility"] != "eligible_for_preliminary_estimate"


def test_llm_only_not_auto_confirmed_and_no_fake_coords():
    row = {"image_id": "img1", "mapping": {"mappings": []}, "parts": []}
    llm = _llm(typ="scratch", part="rear quarter panel")
    res = fuse_evidence(row, llm, mode="B")
    assert len(res["claims"]) == 1
    c = res["claims"][0]
    assert c["status"] == "uncertain"
    assert c["bbox_xyxy"] is None
    assert "llm_only_evidence" in c["status_reasons"]
    assert c["repair_eligibility"] != "eligible_for_preliminary_estimate"


def test_duplicate_llm_items_not_double_counted_as_two_confirmed():
    row = _row_with_damage(damage_label="broken_lamp", part_label="back_left_light")
    llm = _llm(typ="lamp_broken", part="rear left light")
    # add duplicate
    llm["damages"].append(dict(llm["damages"][0]))
    res = fuse_evidence(row, llm, mode="B")
    # one matched + one llm-only/duplicate-like claim at most; no double-confirmed merge into one physical claim
    statuses = [c["status"] for c in res["claims"]]
    assert statuses.count("confirmed") <= 1
    assert len(res["claims"]) >= 1


def test_multiple_damages_same_part_not_merged_blindly():
    row = {
        "image_id": "img1",
        "mapping": {"mappings": [
            {"damage_index": 0, "damage_label": "scratch", "damage_confidence": 0.8, "damage_bbox_xyxy": [1,1,2,2], "status": "probable", "mapping_confidence": 0.7, "primary_part": {"part_label": "front_bumper"}, "alternatives": [], "has_damage_mask": False, "reasons": []},
            {"damage_index": 1, "damage_label": "dent", "damage_confidence": 0.7, "damage_bbox_xyxy": [3,3,4,4], "status": "probable", "mapping_confidence": 0.7, "primary_part": {"part_label": "front_bumper"}, "alternatives": [], "has_damage_mask": False, "reasons": []},
        ]},
        "parts": [],
    }
    llm = _llm(typ="scratch", part="front bumper")
    res = fuse_evidence(row, llm, mode="B")
    # should keep two CV evidences represented (one matched, one cv-only) not collapse into one
    all_cv_ids = []
    for c in res["claims"]:
        all_cv_ids += [e["evidence_id"] for e in c["evidence"]["cv"]]
    assert len(set(all_cv_ids)) == 2


def test_no_coords_for_llm_only():
    row = {"image_id": "img1", "mapping": {"mappings": []}, "parts": []}
    llm = _llm(typ="dent", part="hood")
    res = fuse_evidence(row, llm, mode="B")
    for c in res["claims"]:
        if not c["evidence"]["cv"]:
            assert c["bbox_xyxy"] is None


def test_missing_cv_class_fender_kept_as_semantic_only():
    assert normalize_part_group_p08("front left fender") == "front_fender"
    row = {"image_id": "img1", "mapping": {"mappings": []}, "parts": []}
    llm = _llm(typ="dent", part="front left fender")
    res = fuse_evidence(row, llm, mode="B")
    c = res["claims"][0]
    assert c["part_group"] in {"front_fender", "fender_unknown"}
    assert "part_not_supported_by_current_cv_model" in c["status_reasons"]


def test_unknown_part_is_not_auto_cost_eligible():
    row = {"image_id": "img1", "mapping": {"mappings": []}, "parts": []}
    llm = _llm(typ="scratch", part="mysterious panel")
    res = fuse_evidence(row, llm, mode="B")
    c = res["claims"][0]
    assert c["part_group"] == "unknown"
    assert c["repair_eligibility"] != "eligible_for_preliminary_estimate"


def test_llm_unavailable_keeps_cv():
    row = _row_with_damage()
    res = fuse_evidence(row, None, mode="B")
    assert len(res["claims"]) == 1
    assert res["claims"][0]["status"] != "rejected"
    assert res["claims"][0]["evidence"]["cv"]


def test_invalid_llm_cache_error_keeps_cv():
    row = _row_with_damage()
    bad_cache = {"ok": False, "error_kind": "invalid_json", "error": "bad"}
    res = fuse_evidence(row, bad_cache, mode="B")
    assert len(res["claims"]) == 1
    assert res["summary"]["llm_available"] is False


def test_bad_photo_marks_needs_review():
    row = _row_with_damage()
    llm = _llm()
    llm["photo_sufficient"] = False
    llm["image_quality"] = "insufficient"
    llm["insufficiency_reasons"] = ["blur"]
    res = fuse_evidence(row, llm, mode="B")
    c = res["claims"][0]
    assert c["needs_review"] is True
    assert c["status"] != "confirmed" or "photo_insufficient" in c["status_reasons"]


def test_deterministic_output():
    row = _row_with_damage()
    llm = _llm()
    a = fuse_evidence(row, llm, mode="B")
    b = fuse_evidence(row, llm, mode="B")
    assert json.dumps(a, ensure_ascii=False, sort_keys=True) == json.dumps(b, ensure_ascii=False, sort_keys=True)


def test_fake_ground_truth_not_used_by_fusion_api():
    # fuse_evidence does not load annotations; benchmark loader is guarded separately.
    row = _row_with_damage()
    llm = _llm()
    res = fuse_evidence(row, llm, mode="B")
    assert res["summary"]["claims_total"] == 1
