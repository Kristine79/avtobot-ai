"""P1.2.2.B scenario selection & reactive recalculation tests (offline)."""
from __future__ import annotations

import copy

import pytest
from fastapi.testclient import TestClient

import hitl_store
from app import app, reset_rate_limiter_for_tests
from repair_cost_engine import build_repair_cost_estimate

client = TestClient(app)

ENV_VARS = (
    "AVTOBOT_HYBRID_ENABLED",
    "AVTOBOT_PRICING_ENGINE_ENABLED",
    "AVTOBOT_HYBRID_API_KEY",
    "AVTOBOT_HITL_STORE_DIR",
    "AVTOBOT_HYBRID_MODES",
    "AVTOBOT_ASSESSMENT_MODE",
    "AVTOBOT_EXTERNAL_AI_ENABLED",
    "AVTOBOT_RATE_LIMIT_PER_MINUTE",
    "AVTOBOT_CORS_ORIGINS",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AVTOBOT_HITL_STORE_DIR", str(tmp_path / "hitl"))
    reset_rate_limiter_for_tests()
    yield tmp_path
    reset_rate_limiter_for_tests()


def enable_flags(monkeypatch, *, pricing: bool = True, api_key: str | None = None) -> None:
    monkeypatch.setenv("AVTOBOT_HYBRID_ENABLED", "1")
    if pricing:
        monkeypatch.setenv("AVTOBOT_PRICING_ENGINE_ENABLED", "1")
    if api_key is not None:
        monkeypatch.setenv("AVTOBOT_HYBRID_API_KEY", api_key)


def make_payload(damages: list[dict], *, assessment_id: str = "a122b") -> dict:
    return {
        "contract_version": "p10.hybrid.v1",
        "assessment_id": assessment_id,
        "vehicle": {"region": "Москва", "city": "Москва"},
        "processing_status": "ok",
        "demo": True,
        "photos": [
            {
                "photo_id": "p1",
                "processing_status": "ok",
                "primary_findings": damages,
                "additional_candidates": [],
                "conflicts": [],
                "rejected_candidates": [],
                "needs_user_confirmation": False,
                "needs_additional_photos": False,
            }
        ],
        "cross_photo_links": [],
        "source_availability": {"cv_available": True, "llm_available": False, "demo_mode": True},
        "needs_additional_photos": False,
        "needs_user_confirmation": False,
        "processing_errors": [],
        "pipeline_version": "p10.hybrid.v1",
        "model_versions": {"pipeline_version": "p10.hybrid.v1"},
    }


def breakage_damage() -> dict:
    return {
        "damage_id": "d1",
        "vehicle_part": "front_bumper",
        "damage_type": "breakage",
        "side": "unspecified",
        "confidence_status": "probable",
        "repair_eligibility": "requires_inspection",
        "needs_user_confirmation": True,
    }


def scratch_damage() -> dict:
    return {
        "damage_id": "d2",
        "vehicle_part": "front_door",
        "damage_type": "scratch",
        "side": "left",
        "confidence_status": "probable",
        "repair_eligibility": "requires_inspection",
        "needs_user_confirmation": True,
    }


def create_assessment(store_dir, damages: list[dict] | None = None):
    aid = hitl_store.new_assessment_id()
    payload = make_payload(damages if damages is not None else [breakage_damage()], assessment_id=aid)
    created_id, token = hitl_store.create_entry(payload, assessment_id=aid, store_dir=store_dir / "hitl")
    assert created_id == aid
    return aid, token, payload


def scenario(estimate: dict, name: str) -> dict:
    return next(s for s in estimate["repair_vs_replace"] if s["scenario"] == name)


def lines_for(scenario_obj: dict, damage_id: str) -> list[tuple[str, str]]:
    return [
        (line.get("damage_id"), line.get("operation"))
        for line in scenario_obj.get("lines") or []
        if line.get("damage_id") == damage_id
    ]


def all_lines_for(estimate: dict, damage_id: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for scenario_obj in estimate["repair_vs_replace"]:
        for did, op in lines_for(scenario_obj, damage_id):
            out.append((scenario_obj["scenario"], did, op))
    return out


def part_payload(**overrides) -> dict:
    payload = {
        "damage_id": "d1",
        "operation": "replace_part",
        "canonical_part": "front_bumper",
        "category": "part",
        "price": 25000,
        "price_type": "FIXED_PRICE",
    }
    payload.update(overrides)
    return payload


def labor_payload(**overrides) -> dict:
    payload = {
        "damage_id": "d2",
        "operation": "paint_element",
        "canonical_part": "front_door",
        "category": "labor",
        "price": 5000,
        "price_type": "FIXED_PRICE",
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Engine: per-detail scenario selection, applicability, mutual exclusivity
# ---------------------------------------------------------------------------


def test_engine_selection_repair_keeps_only_repair_ops():
    assessment = make_payload([breakage_damage(), scratch_damage()])
    est = build_repair_cost_estimate(
        assessment, manual_prices=[], scenario_selections={"d1": "repair"}
    )
    confirmations = {d["damage_id"]: d for d in est["confirmed_damages"]}
    assert confirmations["d1"]["applicable_scenarios"] == ["repair", "replace", "diagnostics"]
    assert confirmations["d1"]["selected_scenario"] == "repair"
    assert confirmations["d1"]["selection_inapplicable"] is False
    repair = scenario(est, "REPAIR")
    replace = scenario(est, "REPLACE")
    assert ("d1", "structural_repair") in lines_for(repair, "d1")
    assert lines_for(replace, "d1") == []
    # Every operation belongs to exactly one selected scenario, never both.
    d1_all = all_lines_for(est, "d1")
    assert all(sc_name == "REPAIR" for sc_name, _did, _op in d1_all)


def test_engine_selection_replace_keeps_only_replace_ops_and_never_sums():
    assessment = make_payload([breakage_damage(), scratch_damage()])
    est = build_repair_cost_estimate(
        assessment, manual_prices=[], scenario_selections={"d1": "replace"}
    )
    repair = scenario(est, "REPAIR")
    replace = scenario(est, "REPLACE")
    assert lines_for(repair, "d1") == []
    replace_lines = lines_for(replace, "d1")
    assert ("d1", "replace_part") in replace_lines
    assert ("d1", "structural_repair") not in replace_lines
    # d2 (scratch) has no applicable replace scenario and stays in REPAIR only.
    assert ("d2", "paint_element") in lines_for(repair, "d2")
    assert lines_for(replace, "d2") == []
    # Repair and replace alternatives are never both populated for the same detail.
    assert not (set(lines_for(repair, "d1")) & set(lines_for(replace, "d1")))
    # Selected replace uses only REPLACE for d1; repair lines do not gain d1 cost.
    d1_all = all_lines_for(est, "d1")
    assert d1_all and all(sc_name == "REPLACE" for sc_name, _did, _op in d1_all)
    # Parent estimate still exposes separate scenario objects (not one summed total).
    assert all(s["final_total"] is None for s in est["repair_vs_replace"])


def test_engine_selection_diagnostics_separates_diagnostic_ops():
    assessment = make_payload([breakage_damage(), scratch_damage()])
    est = build_repair_cost_estimate(
        assessment, manual_prices=[], scenario_selections={"d1": "diagnostics"}
    )
    repair = scenario(est, "REPAIR")
    replace = scenario(est, "REPLACE")
    diagnostics = scenario(est, "DIAGNOSTICS")
    assert lines_for(repair, "d1") == []
    assert lines_for(replace, "d1") == []
    assert lines_for(diagnostics, "d1") == [("d1", "diagnostic_required")]
    # Other details keep their normal repair lines; diagnostics not duplicated.
    assert ("d2", "surface_repair") in lines_for(repair, "d2")
    all_d1 = all_lines_for(est, "d1")
    assert all_d1 == [("DIAGNOSTICS", "d1", "diagnostic_required")]


def test_engine_unselected_damage_keeps_alternatives_separate():
    assessment = make_payload([breakage_damage()])
    est = build_repair_cost_estimate(assessment, manual_prices=[], scenario_selections={})
    repair = scenario(est, "REPAIR")
    replace = scenario(est, "REPLACE")
    repair_lines = lines_for(repair, "d1")
    replace_lines = lines_for(replace, "d1")
    assert ("d1", "structural_repair") in repair_lines
    assert ("d1", "replace_part") not in repair_lines
    assert ("d1", "replace_part") in replace_lines
    assert ("d1", "structural_repair") not in replace_lines
    # Alternatives are separate scenario totals and never summed into one total.
    assert all(s["final_total"] is None for s in est["repair_vs_replace"])
    assert "combined_total" not in est
    # Within one scenario no operation for a detail is listed twice.
    for scenario_obj in est["repair_vs_replace"]:
        keys = [
            (line.get("damage_id"), line.get("operation"))
            for line in scenario_obj.get("lines") or []
        ]
        assert len(keys) == len(set(keys))
    assert est["scenario_selections"] == {}
    assert est["confirmed_damages"][0]["selected_scenario"] is None


def test_engine_non_applicable_selection_reported_not_applied():
    assessment = make_payload([scratch_damage()])
    est = build_repair_cost_estimate(
        assessment, manual_prices=[], scenario_selections={"d2": "replace"}
    )
    confirm = est["confirmed_damages"][0]
    assert confirm["applicable_scenarios"] == ["repair"]
    assert confirm["selected_scenario"] is None
    assert confirm["requested_scenario"] == "replace"
    assert confirm["selection_inapplicable"] is True
    assert est["inapplicable_selections"] == [
        {
            "damage_id": "d2",
            "requested_scenario": "replace",
            "reason": "not_applicable_after_change",
        }
    ]
    # Only the applicable repair scenario is produced from the stale request.
    assert scenario(est, "REPLACE")["lines"] == []
    assert lines_for(scenario(est, "REPAIR"), "d2")


def test_engine_manual_price_matches_exact_damage_and_operation():
    assessment = make_payload([breakage_damage(), scratch_damage()])
    manual = [
        {
            "manual_price_id": "mp_part_d1",
            "damage_id": "d1",
            "operation": "replace_part",
            "canonical_part": "front_bumper",
            "category": "part",
            "price": 25000,
            "price_min": 25000,
            "price_max": 25000,
            "price_type": "FIXED_PRICE",
            "currency": "RUB",
            "source": "user_provided",
            "user_provided": True,
            "verified": False,
        },
        # Another detail's manual replacement price must not leak onto d1.
        {
            "manual_price_id": "mp_part_d2",
            "damage_id": "d2",
            "operation": "replace_part",
            "canonical_part": "front_door",
            "category": "part",
            "price": 999999,
            "price_min": 999999,
            "price_max": 999999,
            "price_type": "FIXED_PRICE",
            "currency": "RUB",
            "source": "user_provided",
            "user_provided": True,
            "verified": False,
        },
    ]
    est = build_repair_cost_estimate(
        assessment, manual_prices=manual, scenario_selections={"d1": "replace"}
    )
    replace = scenario(est, "REPLACE")
    part_line = next(
        line for line in replace["lines"] if line["damage_id"] == "d1" and line["operation"] == "replace_part"
    )
    assert part_line["priced"]["low"]["amount"] == "25000.00"
    assert est["manual_prices_used"] == ["mp_part_d1"]
    # d2's manual price has no matching operation line in the estimate at all.
    excluded = {item["manual_price_id"]: item for item in est["excluded_manual_prices"]}
    assert excluded["mp_part_d2"]["included"] is False
    assert excluded["mp_part_d2"]["reason"] == "operation_not_applicable_after_change"
    # Repair scenario never shows d1's replace manual price.
    repair = scenario(est, "REPAIR")
    assert repair["manual_prices_used"] == []


def test_engine_manual_price_excluded_by_scenario_selection_still_in_history():
    assessment = make_payload([breakage_damage()])
    manual = [
        {
            "manual_price_id": "mp_part_d1",
            "damage_id": "d1",
            "operation": "replace_part",
            "canonical_part": "front_bumper",
            "category": "part",
            "price": 25000,
            "price_min": 25000,
            "price_max": 25000,
            "price_type": "FIXED_PRICE",
            "currency": "RUB",
            "source": "user_provided",
            "user_provided": True,
            "verified": False,
        }
    ]
    est = build_repair_cost_estimate(
        assessment, manual_prices=manual, scenario_selections={"d1": "repair"}
    )
    repair = scenario(est, "REPAIR")
    assert repair["manual_prices_used"] == []
    assert repair["cost_breakdown"]["parts"]["has_data"] is False
    assert est["manual_prices_used"] == []
    excluded = est["excluded_manual_prices"]
    assert len(excluded) == 1
    assert excluded[0]["manual_price_id"] == "mp_part_d1"
    assert excluded[0]["reason"] == "excluded_by_scenario_selection"
    # Original stored record is not mutated by recalculation.
    assert manual[0]["price"] == 25000
    assert "included" not in manual[0]


# ---------------------------------------------------------------------------
# Scenario selection API: ownership, validation, persistence, revision
# ---------------------------------------------------------------------------


def test_scenario_selection_api_ownership_validation_revision_and_persistence(
    monkeypatch, clean_env
):
    enable_flags(monkeypatch, pricing=True, api_key="secret-key")
    aid, token, original = create_assessment(clean_env, [breakage_damage(), scratch_damage()])
    other_aid, other_token, _ = create_assessment(clean_env, [breakage_damage()])
    url = f"/v3/assessment/{aid}/scenario-selection"
    pricing_url = f"/v3/assessment/{aid}/pricing"
    headers = {"X-API-Key": "secret-key", "X-Assessment-Token": token}

    initial = client.get(pricing_url, headers=headers)
    assert initial.status_code == 200
    initial_body = initial.json()
    assert initial_body["revision"] == 0
    assert initial_body["scenario_selections"] == {}

    # Ownership / key checks come before validation.
    assert client.post(url, json={"damage_id": "d1", "scenario": "replace"}).status_code == 401
    missing_token = client.post(
        url, headers={"X-API-Key": "secret-key"}, json={"damage_id": "d1", "scenario": "replace"}
    )
    assert missing_token.status_code == 403
    assert missing_token.json()["detail"] == "assessment_token_required"
    wrong_token = client.post(
        url,
        headers={"X-API-Key": "secret-key", "X-Assessment-Token": other_token},
        json={"damage_id": "d1", "scenario": "replace"},
    )
    assert wrong_token.status_code == 403
    assert wrong_token.json()["detail"] == "invalid_assessment_token"
    assert hitl_store.load_entry(aid, token, store_dir=clean_env / "hitl")["scenario_selections"] == {}

    # Validation errors are controlled 422s and do not mutate state.
    for bad in (
        {"damage_id": "", "scenario": "repair"},
        {"damage_id": "d1", "scenario": "economy"},
        {"damage_id": "d1", "scenario": "replace_part"},
        {"damage_id": "missing", "scenario": "repair"},
        # d2 is a scratch: replace is not applicable.
        {"damage_id": "d2", "scenario": "replace"},
        {"damage_id": "d2", "scenario": "diagnostics"},
    ):
        res = client.post(url, headers=headers, json=bad)
        assert res.status_code == 422, bad
        assert res.json()["detail"] == "invalid_scenario_selection"

    unchanged = client.get(pricing_url, headers=headers).json()
    assert unchanged["revision"] == 0
    assert unchanged["scenario_selections"] == {}

    # Select replace for d1.
    selected = client.post(url, headers=headers, json={"damage_id": "d1", "scenario": "replace"})
    assert selected.status_code == 200
    body = selected.json()
    assert body["assessment_id"] == aid
    assert body["damage_id"] == "d1"
    assert body["scenario"] == "replace"
    assert body["scenario_selections"] == {"d1": "replace"}
    assert body["revision"] == 1

    after = client.get(pricing_url, headers=headers).json()
    assert after["revision"] == 1
    assert after["scenario_selections"] == {"d1": "replace"}
    est = after["estimate"]
    assert est["scenario_selections"] == {"d1": "replace"}
    assert est["confirmed_damages"][0]["selected_scenario"] == "replace"
    assert scenario(est, "REPLACE")["lines"]
    assert lines_for(scenario(est, "REPLACE"), "d1")
    assert lines_for(scenario(est, "REPAIR"), "d1") == []

    # Persisted in the store and AI evidence payload is untouched.
    raw = hitl_store.load_entry(aid, token, store_dir=clean_env / "hitl")
    assert raw["scenario_selections"] == {"d1": "replace"}
    assert raw["ai_result"] == original
    assert raw["revision"] == 1

    # Foreign token must not alter the selection or another assessment.
    foreign = client.post(
        f"/v3/assessment/{other_aid}/scenario-selection",
        headers={"X-API-Key": "secret-key", "X-Assessment-Token": token},
        json={"damage_id": "d1", "scenario": "replace"},
    )
    assert foreign.status_code == 403
    assert hitl_store.load_entry(other_aid, other_token, store_dir=clean_env / "hitl")[
        "scenario_selections"
    ] == {}

    # Clear selection restores both alternatives and increments revision.
    cleared = client.post(url, headers=headers, json={"damage_id": "d1", "scenario": None})
    assert cleared.status_code == 200
    assert cleared.json()["scenario_selections"] == {}
    assert cleared.json()["revision"] == 2
    after_clear = client.get(pricing_url, headers=headers).json()["estimate"]
    assert ("d1", "structural_repair") in lines_for(scenario(after_clear, "REPAIR"), "d1")
    assert ("d1", "replace_part") in lines_for(scenario(after_clear, "REPLACE"), "d1")

    # Unknown assessment / disabled feature flag.
    missing = client.post(
        "/v3/assessment/doesnotexist/scenario-selection",
        headers=headers,
        json={"damage_id": "d1", "scenario": "repair"},
    )
    assert missing.status_code == 404
    assert missing.json()["detail"] == "assessment_not_found"


def test_scenario_selection_requires_hybrid_flag(monkeypatch, clean_env):
    aid, token, _ = create_assessment(clean_env)
    res = client.post(
        f"/v3/assessment/{aid}/scenario-selection",
        headers={"X-Assessment-Token": token},
        json={"damage_id": "d1", "scenario": "replace"},
    )
    assert res.status_code == 503
    assert res.json()["detail"] == "hybrid_experimental_disabled"


# ---------------------------------------------------------------------------
# Reactive recalculation after HITL actions
# ---------------------------------------------------------------------------


def _pricing(monkeypatch, clean_env, *, with_manual: bool = True):
    enable_flags(monkeypatch, pricing=True)
    aid, token, original = create_assessment(clean_env, [breakage_damage(), scratch_damage()])
    headers = {"X-Assessment-Token": token}
    pricing_url = f"/v3/assessment/{aid}/pricing"
    manual_url = f"/v3/assessment/{aid}/manual-price"
    selection_url = f"/v3/assessment/{aid}/scenario-selection"
    review_url = f"/v3/assessment/{aid}/review"
    prices: dict[str, str] = {}
    if with_manual:
        part = client.post(manual_url, headers=headers, json=part_payload())
        labor = client.post(manual_url, headers=headers, json=labor_payload())
        assert part.status_code == 200 and labor.status_code == 200
        prices["part"] = part.json()["manual_price"]["manual_price_id"]
        prices["labor"] = labor.json()["manual_price"]["manual_price_id"]
    return {
        "aid": aid,
        "token": token,
        "original": original,
        "headers": headers,
        "pricing_url": pricing_url,
        "manual_url": manual_url,
        "selection_url": selection_url,
        "review_url": review_url,
        "prices": prices,
    }


def test_reactive_reject_removes_cost_and_explains_inapplicable_manual_price(
    monkeypatch, clean_env
):
    ctx = _pricing(monkeypatch, clean_env)
    part_id, labor_id = ctx["prices"]["part"], ctx["prices"]["labor"]
    before = client.get(ctx["pricing_url"], headers=ctx["headers"]).json()
    assert set(before["estimate"]["manual_prices_used"]) == {part_id, labor_id}
    assert before["estimate"]["excluded_manual_prices"] == []
    assert "5000.00" in str(scenario(before["estimate"], "REPAIR")["known_subtotal"])

    # Reject d2 (scratch) via HITL review endpoint.
    rejected = client.post(
        ctx["review_url"],
        headers=ctx["headers"],
        json={"action": "reject", "photo_id": "p1", "damage_id": "d2", "comment": "не повреждение"},
    )
    assert rejected.status_code == 200
    review_body = rejected.json()
    assert review_body["revision"] == before["revision"] + 1
    # Original AI evidence stays immutable after reject (derived review fields absent).
    original_d2 = next(
        item
        for item in review_body["original_ai_result"]["photos"][0]["primary_findings"]
        if item["damage_id"] == "d2"
    )
    assert original_d2["user_status"] is None
    assert original_d2["user_overrides"] is None
    assert review_body["original_ai_result"]["user_review"] is None

    after = client.get(ctx["pricing_url"], headers=ctx["headers"]).json()
    assert after["revision"] == review_body["revision"]
    est = after["estimate"]
    assert [d["damage_id"] for d in est["confirmed_damages"]] == ["d1"]
    assert labor_id not in est["manual_prices_used"]
    assert part_id in est["manual_prices_used"]
    repair = scenario(est, "REPAIR")
    assert all(line["damage_id"] != "d2" for line in repair["lines"])
    assert "5000" not in str(repair["known_subtotal"])
    excluded = {item["manual_price_id"]: item for item in est["excluded_manual_prices"]}
    assert excluded[labor_id]["reason"] == "damage_not_in_current_estimate"
    assert excluded[labor_id]["included"] is False
    # History is preserved: manual price record still listed and editable/deletable.
    assert [p["manual_price_id"] for p in after["manual_prices"]] == [part_id, labor_id]
    raw = hitl_store.load_entry(ctx["aid"], ctx["token"], store_dir=clean_env / "hitl")
    assert len(raw["manual_prices"]) == 2
    assert raw["ai_result"] == ctx["original"]

    # Deleting the excluded price still works and keeps the estimate intact.
    deleted = client.delete(f"{ctx['manual_url']}/{labor_id}", headers=ctx["headers"])
    assert deleted.status_code == 200
    after_delete = client.get(ctx["pricing_url"], headers=ctx["headers"]).json()
    assert [p["manual_price_id"] for p in after_delete["manual_prices"]] == [part_id]
    assert part_id in after_delete["estimate"]["manual_prices_used"]


def test_reactive_change_part_and_type_exclude_stale_manual_price_and_selection(
    monkeypatch, clean_env
):
    ctx = _pricing(monkeypatch, clean_env)
    part_id = ctx["prices"]["part"]
    # Select replacement for d1 so its part manual price is active.
    sel = client.post(ctx["selection_url"], headers=ctx["headers"], json={"damage_id": "d1", "scenario": "replace"})
    assert sel.status_code == 200
    est_before = client.get(ctx["pricing_url"], headers=ctx["headers"]).json()["estimate"]
    assert part_id in est_before["manual_prices_used"]
    assert scenario(est_before, "REPLACE")["cost_breakdown"]["parts"]["low"]["amount"] == "25000.00"

    # Change part: the old front_bumper manual price must not apply to front_door.
    changed_part = client.post(
        ctx["review_url"],
        headers=ctx["headers"],
        json={"action": "change_part", "photo_id": "p1", "damage_id": "d1", "new_value": "front_door"},
    )
    assert changed_part.status_code == 200
    after_part = client.get(ctx["pricing_url"], headers=ctx["headers"]).json()
    assert after_part["revision"] == changed_part.json()["revision"]
    est_part = after_part["estimate"]
    excluded = {item["manual_price_id"]: item for item in est_part["excluded_manual_prices"]}
    assert excluded[part_id]["reason"] == "part_changed_or_mismatch"
    assert part_id not in est_part["manual_prices_used"]
    replace_after_part = scenario(est_part, "REPLACE")
    assert replace_after_part["cost_breakdown"]["parts"]["has_data"] is False
    assert "25000" not in str(replace_after_part["known_subtotal"])
    # Part override tracked, original AI evidence untouched.
    raw = hitl_store.load_entry(ctx["aid"], ctx["token"], store_dir=clean_env / "hitl")
    assert raw["ai_result"] == ctx["original"]
    changed = next(
        item for item in raw["final"]["photos"][0]["primary_findings"] if item["damage_id"] == "d1"
    )
    assert changed["vehicle_part"] == "front_door"
    assert changed["user_overrides"]["original_vehicle_part"] == "front_bumper"

    # Now change type to scratch: selection "replace" is no longer applicable.
    changed_type = client.post(
        ctx["review_url"],
        headers=ctx["headers"],
        json={"action": "change_type", "photo_id": "p1", "damage_id": "d1", "new_value": "scratch"},
    )
    assert changed_type.status_code == 200
    after_type = client.get(ctx["pricing_url"], headers=ctx["headers"]).json()
    assert after_type["revision"] == changed_type.json()["revision"]
    est_type = after_type["estimate"]
    d1 = next(d for d in est_type["confirmed_damages"] if d["damage_id"] == "d1")
    assert d1["applicable_scenarios"] == ["repair"]
    assert d1["selected_scenario"] is None
    assert d1["selection_inapplicable"] is True
    assert d1["requested_scenario"] == "replace"
    assert est_type["inapplicable_selections"] == [
        {
            "damage_id": "d1",
            "requested_scenario": "replace",
            "reason": "not_applicable_after_change",
        }
    ]
    # Stored stale selection stays in history but contributes zero lines/cost.
    repair_lines = scenario(est_type, "REPAIR")["lines"]
    assert any(line["damage_id"] == "d1" and line["operation"] == "surface_repair" for line in repair_lines)
    excluded_type = {item["manual_price_id"]: item for item in est_type["excluded_manual_prices"]}
    assert part_id in excluded_type
    assert excluded_type[part_id]["included"] is False
    # A fresh applicable selection can be made after the correction.
    reselect = client.post(
        ctx["selection_url"], headers=ctx["headers"], json={"damage_id": "d1", "scenario": "repair"}
    )
    assert reselect.status_code == 200
    assert reselect.json()["scenario_selections"]["d1"] == "repair"


def test_reactive_change_side_and_add_missing_damage_recalculate(monkeypatch, clean_env):
    ctx = _pricing(monkeypatch, clean_env, with_manual=False)
    before = client.get(ctx["pricing_url"], headers=ctx["headers"]).json()
    initial_ids = {d["damage_id"] for d in before["estimate"]["confirmed_damages"]}
    assert initial_ids == {"d1", "d2"}

    # Change side: persisted override and revision bump; pricing reflects current data.
    changed_side = client.post(
        ctx["review_url"],
        headers=ctx["headers"],
        json={"action": "change_side", "photo_id": "p1", "damage_id": "d2", "new_value": "right"},
    )
    assert changed_side.status_code == 200
    side_rev = changed_side.json()["revision"]
    assert side_rev == before["revision"] + 1
    after_side = client.get(ctx["pricing_url"], headers=ctx["headers"]).json()
    assert after_side["revision"] == side_rev
    d2 = next(d for d in after_side["estimate"]["confirmed_damages"] if d["damage_id"] == "d2")
    assert d2["side"] == "right"

    # Add missing damage: new user detail appears in the recalculated estimate.
    added = client.post(
        ctx["review_url"],
        headers=ctx["headers"],
        json={
            "action": "add_damage",
            "photo_id": "p1",
            "new_damage": {"damage_type": "crack", "vehicle_part": "front_glass", "side": "left"},
        },
    )
    assert added.status_code == 200
    after_add = client.get(ctx["pricing_url"], headers=ctx["headers"]).json()
    assert after_add["revision"] == added.json()["revision"]
    assert after_add["revision"] > side_rev
    new_ids = {d["damage_id"] for d in after_add["estimate"]["confirmed_damages"]}
    assert len(new_ids) == 3
    new_damage_id = next(did for did in new_ids if did.startswith("user:"))
    all_ops = {
        op
        for sc in after_add["estimate"]["repair_vs_replace"]
        for line in sc["lines"]
        if line["damage_id"] == new_damage_id
        for op in [line["operation"]]
    }
    assert "replace_part" in all_ops
    # Original AI findings remain untouched.
    raw = hitl_store.load_entry(ctx["aid"], ctx["token"], store_dir=clean_env / "hitl")
    assert raw["ai_result"] == ctx["original"]


def test_reactive_confirm_and_scenario_selection_combination(monkeypatch, clean_env):
    enable_flags(monkeypatch, pricing=True)
    aid, token, original = create_assessment(clean_env, [breakage_damage(), scratch_damage()])
    headers = {"X-Assessment-Token": token}
    pricing_url = f"/v3/assessment/{aid}/pricing"
    review_url = f"/v3/assessment/{aid}/review"
    selection_url = f"/v3/assessment/{aid}/scenario-selection"
    manual_url = f"/v3/assessment/{aid}/manual-price"

    added = client.post(manual_url, headers=headers, json=part_payload())
    mid = added.json()["manual_price"]["manual_price_id"]
    selected = client.post(selection_url, headers=headers, json={"damage_id": "d1", "scenario": "replace"})
    assert selected.status_code == 200

    confirmed = client.post(
        review_url,
        headers=headers,
        json={"action": "confirm", "photo_id": "p1", "damage_id": "d1"},
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["revision"] == 3
    # Confirm does not reset the per-detail scenario selection or manual prices.
    final = confirmed.json()["final_assessment"]
    assert final["user_review"]["reviewed"] is True
    stored = hitl_store.load_entry(aid, token, store_dir=clean_env / "hitl")
    assert stored["final"]["pricing_prep"]["repair_cost_estimate"]["scenario_selections"] == {
        "d1": "replace"
    }
    after = client.get(pricing_url, headers=headers).json()
    assert after["revision"] == 3
    est = after["estimate"]
    assert est["scenario_selections"] == {"d1": "replace"}
    assert mid in est["manual_prices_used"]
    assert lines_for(scenario(est, "REPAIR"), "d1") == []
    assert ("d1", "replace_part") in lines_for(scenario(est, "REPLACE"), "d1")
    d1 = next(d for d in est["confirmed_damages"] if d["damage_id"] == "d1")
    assert d1["user_status"] == "confirmed_by_user"
    raw = hitl_store.load_entry(aid, token, store_dir=clean_env / "hitl")
    assert raw["ai_result"] == original


def test_stale_reference_not_reapplied_and_revisions_are_monotonic(monkeypatch, clean_env):
    ctx = _pricing(monkeypatch, clean_env, with_manual=False)
    pricing_url = ctx["pricing_url"]
    headers = ctx["headers"]

    r0 = client.get(pricing_url, headers=headers).json()["revision"]
    assert r0 == 0

    # Selection bumps revision.
    s1 = client.post(ctx["selection_url"], headers=headers, json={"damage_id": "d1", "scenario": "replace"})
    assert s1.json()["revision"] == 1
    # Manual add bumps revision.
    m1 = client.post(ctx["manual_url"], headers=headers, json=part_payload())
    mid = m1.json()["manual_price"]["manual_price_id"]
    r_after_manual = client.get(pricing_url, headers=headers).json()["revision"]
    assert r_after_manual == 2
    # Review action bumps revision.
    rej = client.post(
        ctx["review_url"],
        headers=headers,
        json={"action": "reject", "photo_id": "p1", "damage_id": "d1", "comment": "removed"},
    )
    assert rej.status_code == 200
    r_after_reject = rej.json()["revision"]
    assert r_after_reject == 3
    assert client.get(pricing_url, headers=headers).json()["revision"] == 3

    # Removed damage's stored selection and manual price must not be applied.
    after_reject = client.get(pricing_url, headers=headers).json()
    est = after_reject["estimate"]
    assert "d1" not in {d["damage_id"] for d in est["confirmed_damages"]}
    assert all(line["damage_id"] != "d1" for sc in est["repair_vs_replace"] for line in sc["lines"])
    assert mid not in est["manual_prices_used"]
    assert any(
        item["manual_price_id"] == mid and item["reason"] == "damage_not_in_current_estimate"
        for item in est["excluded_manual_prices"]
    )
    assert {
        "damage_id": "d1",
        "requested_scenario": "replace",
        "reason": "damage_not_in_current_estimate",
    } in est["inapplicable_selections"]
    # Clearing the stale selection explains removal and bumps revision once.
    cleared = client.post(ctx["selection_url"], headers=headers, json={"damage_id": "d1", "scenario": None})
    assert cleared.status_code == 200
    assert cleared.json()["revision"] == r_after_reject + 1
    assert cleared.json()["scenario_selections"] == {}
    # Manual price edit/delete on the excluded record still works (P1.2.2.A preserved).
    edited = client.post(
        ctx["manual_url"], headers=headers, json=part_payload(manual_price_id=mid, price=30000)
    )
    assert edited.status_code == 200
    assert edited.json()["manual_price"]["manual_price_id"] == mid
    r_edited = client.get(pricing_url, headers=headers).json()["revision"]
    assert r_edited == cleared.json()["revision"] + 1
    deleted = client.delete(f"{ctx['manual_url']}/{mid}", headers=headers)
    assert deleted.status_code == 200
    r_deleted = client.get(pricing_url, headers=headers).json()["revision"]
    assert r_deleted == r_edited + 1
    # Monotonic revision history observed at every step.
    assert [r0, 1, 2, r_after_reject, cleared.json()["revision"], r_edited, r_deleted] == list(
        range(7)
    )


def test_engine_recalculation_is_deterministic_and_immutable_input():
    assessment = make_payload([breakage_damage(), scratch_damage()])
    snapshot = copy.deepcopy(assessment)
    selections = {"d1": "replace"}
    manual = [
        {
            "manual_price_id": "mp1",
            "damage_id": "d1",
            "operation": "replace_part",
            "canonical_part": "front_bumper",
            "category": "part",
            "price": 25000,
            "price_min": 25000,
            "price_max": 25000,
            "price_type": "FIXED_PRICE",
            "currency": "RUB",
            "source": "user_provided",
            "user_provided": True,
            "verified": False,
        }
    ]
    manual_snapshot = copy.deepcopy(manual)
    first = build_repair_cost_estimate(assessment, manual_prices=manual, scenario_selections=selections)
    second = build_repair_cost_estimate(assessment, manual_prices=manual, scenario_selections=selections)
    assert first == second
    assert assessment == snapshot
    assert manual == manual_snapshot
    # No line is counted in both repair and replace for the selected damage.
    repair_ops = {(l["damage_id"], l["operation"]) for l in scenario(first, "REPAIR")["lines"]}
    replace_ops = {(l["damage_id"], l["operation"]) for l in scenario(first, "REPLACE")["lines"]}
    assert not (repair_ops & replace_ops)
