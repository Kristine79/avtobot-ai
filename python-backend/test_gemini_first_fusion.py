"""P0.9 regression tests for Gemini-first Evidence Fusion (strategy G)."""

import json

from evidence_fusion import ENGINE_VERSION
from gemini_first_fusion import (
    ENGINE_VERSION_G,
    claim_to_damage_contract,
    fuse_evidence_gemini_first,
    g_claims_to_predictions,
)


def _row_with_damage(damage_label="dent", part_label="front_bumper", conf=0.8, mapping_status="confirmed", bbox=None):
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


def _llm(typ="dent", part="front bumper", certainty="certain", damage_present="yes", photo_sufficient=True, artifact="none", location="center"):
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
                "approximate_location": location,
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


def _buckets(res):
    return {
        "primary": res["primary_findings"],
        "additional": res["additional_candidates"],
        "conflicts": res["conflicts"],
        "rejected": res["rejected_candidates"],
    }


def test_g_matched_finding_is_primary_with_cv_verification():
    res = fuse_evidence_gemini_first(_row_with_damage(), _llm(), provider="gemini", model_id="m", mode="B")
    b = _buckets(res)
    assert len(b["primary"]) == 1
    c = b["primary"][0]
    assert c["status"] == "confirmed"
    assert any("not_proof" in r for r in c["status_reasons"])
    assert c["cv_verification"]["type_relation"] == "exact_type"
    assert c["bbox_xyxy"] == [10, 10, 100, 100]  # localization comes from CV
    assert c["is_calibrated_probability"] is False
    assert c["repair_eligibility"] == "eligible_for_preliminary_estimate"
    # provenance of both sides kept
    assert len(c["evidence"]["cv"]) == 1 and len(c["evidence"]["llm"]) == 1


def test_g_confirmed_requires_more_than_agreement_llm_uncertain():
    res = fuse_evidence_gemini_first(_row_with_damage(), _llm(certainty="uncertain"), mode="B")
    c = res["primary_findings"][0]
    assert c["status"] == "probable"
    assert "llm_uncertain" in c["status_reasons"]
    assert c["needs_review"] is True


def test_g_cv_only_goes_to_additional_candidates_never_removed():
    row = _row_with_damage()
    llm = _llm(damage_present="no")
    res = fuse_evidence_gemini_first(row, llm, mode="B")
    b = _buckets(res)
    assert len(b["additional"]) == 1
    assert len(b["primary"]) == 0
    c = b["additional"][0]
    assert "cv_only_evidence" in c["status_reasons"]
    assert "possible_llm_miss_needs_review" in c["status_reasons"]
    assert c["status"] != "rejected"
    assert res["summary"]["cv_evidence_removed"] == 0
    assert res["summary"]["cv_evidence_preserved"] == 1


def test_g_llm_only_is_primary_but_uncertain_without_coords():
    row = {"image_id": "img1", "mapping": {"mappings": []}, "parts": []}
    res = fuse_evidence_gemini_first(row, _llm(typ="scratch", part="rear quarter panel"), mode="B")
    b = _buckets(res)
    assert len(b["primary"]) == 1
    c = b["primary"][0]
    assert c["status"] == "uncertain"
    assert "llm_only_not_auto_confirmed" in c["status_reasons"]
    assert c["bbox_xyxy"] is None  # coordinates never invented for LLM
    assert c["repair_eligibility"] != "eligible_for_preliminary_estimate"


def test_g_type_conflict_same_part_goes_to_conflicts_bucket():
    row = _row_with_damage(damage_label="dent", part_label="front_bumper")
    llm = _llm(typ="scratch", part="front bumper")
    res = fuse_evidence_gemini_first(row, llm, mode="B")
    b = _buckets(res)
    assert len(b["conflicts"]) == 1
    assert len(b["primary"]) == 0
    c = b["conflicts"][0]
    assert c["conflict"] is True
    assert c["status"] == "uncertain"
    assert "same_part_different_type_possible_different_physical_damage" in c["status_reasons"]
    # both sides preserved
    assert len(c["evidence"]["llm"]) == 1
    assert len(c["evidence"]["cv"]) == 1
    assert "conflict_never_auto_resolved" in c["status_reasons"]


def test_g_part_conflict_goes_to_conflicts_bucket():
    row = _row_with_damage(damage_label="dent", part_label="front_bumper")
    llm = _llm(typ="dent", part="hood")
    res = fuse_evidence_gemini_first(row, llm, mode="B")
    b = _buckets(res)
    assert len(b["conflicts"]) == 1
    c = b["conflicts"][0]
    assert "same_or_compatible_type_different_part" in c["status_reasons"]
    assert any("cv_part:" in r for r in c["status_reasons"])
    assert any("llm_part:" in r for r in c["status_reasons"])


def test_g_multiple_damages_same_part_not_merged():
    row = {
        "image_id": "img1",
        "mapping": {"mappings": [
            {"damage_index": 0, "damage_label": "scratch", "damage_confidence": 0.8, "damage_bbox_xyxy": [1, 1, 2, 2], "status": "confirmed", "mapping_confidence": 0.7, "primary_part": {"part_label": "front_bumper"}, "alternatives": [], "has_damage_mask": False, "reasons": []},
            {"damage_index": 1, "damage_label": "dent", "damage_confidence": 0.7, "damage_bbox_xyxy": [3, 3, 4, 4], "status": "confirmed", "mapping_confidence": 0.7, "primary_part": {"part_label": "front_bumper"}, "alternatives": [], "has_damage_mask": False, "reasons": []},
        ]},
        "parts": [],
    }
    llm = _llm(typ="scratch", part="front bumper")
    res = fuse_evidence_gemini_first(row, llm, mode="B")
    all_cv_ids = []
    for c in res["claims"]:
        all_cv_ids += [e["evidence_id"] for e in c["evidence"]["cv"]]
    assert len(set(all_cv_ids)) == 2  # both CV evidences survive (one matched, one candidate)


def test_g_unsupported_cv_class_keeps_gemini_semantics():
    row = {"image_id": "img1", "mapping": {"mappings": []}, "parts": []}
    res = fuse_evidence_gemini_first(row, _llm(typ="dent", part="front left fender"), mode="B")
    c = res["primary_findings"][0]
    assert c["part_group"] in {"front_fender", "fender_unknown"}
    assert "part_not_supported_by_current_cv_model" in c["status_reasons"]
    assert c["part_cv_supported"] is False  # CV model does not claim fender support


def test_g_no_coords_for_llm_only_and_no_invented_side():
    row = {"image_id": "img1", "mapping": {"mappings": []}, "parts": []}
    res = fuse_evidence_gemini_first(row, _llm(typ="dent", part="hood"), mode="B")
    for c in res["claims"]:
        if not c["evidence"]["cv"]:
            assert c["bbox_xyxy"] is None
            assert c["mask_present"] is False


def test_g_llm_unavailable_keeps_cv_as_candidate():
    res = fuse_evidence_gemini_first(_row_with_damage(), None, mode="B")
    b = _buckets(res)
    assert len(b["additional"]) == 1
    assert any(r.startswith("llm_unavailable") for r in b["additional"][0]["status_reasons"])
    assert res["summary"]["llm_available"] is False


def test_g_invalid_llm_cache_keeps_cv():
    bad_cache = {"ok": False, "error_kind": "invalid_json", "error": "bad"}
    res = fuse_evidence_gemini_first(_row_with_damage(), bad_cache, mode="B")
    assert res["summary"]["llm_available"] is False
    assert len(res["additional_candidates"]) == 1
    assert "invalid_json" in res["additional_candidates"][0]["status_reasons"][-1] or any(
        "llm_unavailable" in r for r in res["additional_candidates"][0]["status_reasons"]
    )


def test_g_cv_unavailable_llm_primary_uncertain():
    row = {"image_id": "img1"}  # no mapping/parts keys at all
    res = fuse_evidence_gemini_first(row, _llm(), mode="B")
    assert res["summary"]["cv_available"] is False
    c = res["primary_findings"][0]
    assert c["status"] == "uncertain"
    assert "cv_unavailable" in c["status_reasons"]


def test_g_rejects_only_exact_duplicates_with_explanation():
    llm = _llm()
    llm["damages"].append(dict(llm["damages"][0]))  # exact duplicate
    res = fuse_evidence_gemini_first(_row_with_damage(), llm, mode="B")
    b = _buckets(res)
    assert len(b["rejected"]) == 1
    r = b["rejected"][0]
    assert r["status"] == "rejected"
    assert "duplicate_within_source" in r["status_reasons"]
    assert r["duplicate_of"] is not None
    assert r["repair_eligibility"] == "excluded_from_auto_estimate"
    # original kept
    assert len(b["primary"]) == 1


def test_g_damage_contract_shape_and_severity():
    res = fuse_evidence_gemini_first(_row_with_damage(), _llm(), mode="B")
    assert len(res["damage_contracts"]) == len([c for c in res["claims"] if c["status"] != "rejected"])
    contract = res["damage_contracts"][0]
    for key in (
        "damage_id", "vehicle_part", "damage_type", "side", "severity",
        "severity_unknown", "evidence", "confidence_status",
        "needs_user_confirmation", "needs_additional_photos",
        "repair_eligibility", "repair_cost",
    ):
        assert key in contract
    assert contract["severity"] == "moderate"  # from LLM visible_severity
    assert contract["severity_unknown"] is False
    assert contract["repair_cost"] is None
    assert "repair_technology_not_determined_from_photo_alone" in contract["notes"]


def test_g_damage_contract_severity_unknown_for_cv_only():
    llm = _llm(damage_present="no")
    res = fuse_evidence_gemini_first(_row_with_damage(), llm, mode="B")
    contract = res["damage_contracts"][0]
    assert contract["severity"] is None
    assert contract["severity_unknown"] is True


def test_g_deterministic_output():
    row = _row_with_damage()
    llm = _llm()
    a = fuse_evidence_gemini_first(row, llm, mode="B")
    b = fuse_evidence_gemini_first(row, llm, mode="B")
    assert json.dumps(a, ensure_ascii=False, sort_keys=True) == json.dumps(b, ensure_ascii=False, sort_keys=True)


def test_g_predictions_default_exclude_rejected_and_candidates():
    llm = _llm()
    llm["damages"].append(dict(llm["damages"][0]))
    row = _row_with_damage()
    res = fuse_evidence_gemini_first(row, llm, mode="B")
    preds = g_claims_to_predictions(res)
    assert all(p["bucket"] in {"primary_findings", "conflicts"} for p in preds)
    preds_all = g_claims_to_predictions(
        res, include_buckets={"primary_findings", "additional_candidates", "conflicts"}
    )
    assert len(preds_all) >= len(preds)


def test_g_engine_versions_distinct_and_f_untouched():
    assert ENGINE_VERSION == "p08.evidence_fusion.v1"
    assert ENGINE_VERSION_G == "p09.gemini_first_fusion.v1"
