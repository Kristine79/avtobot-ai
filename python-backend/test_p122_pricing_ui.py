"""P1.2.2 manual price API/UI contract tests (offline, no external AI)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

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


def make_payload(damage: dict, *, assessment_id: str = "a122") -> dict:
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
                "primary_findings": [damage],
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
    }


def scratch_damage() -> dict:
    return {
        "damage_id": "d2",
        "vehicle_part": "front_door",
        "damage_type": "scratch",
        "side": "left",
        "confidence_status": "probable",
    }


def create_assessment(store_dir: Path, damage: dict) -> tuple[str, str, dict]:
    aid = hitl_store.new_assessment_id()
    payload = make_payload(damage, assessment_id=aid)
    created_id, token = hitl_store.create_entry(
        payload, assessment_id=aid, store_dir=store_dir / "hitl"
    )
    assert created_id == aid
    return aid, token, payload


def scenario(estimate: dict, name: str) -> dict:
    return next(s for s in estimate["repair_vs_replace"] if s["scenario"] == name)


def part_payload(**overrides) -> dict:
    payload = {
        "damage_id": "d1",
        "operation": "replace_part",
        "canonical_part": "front_bumper",
        "category": "part",
        "price": 25000,
        "price_type": "FIXED_PRICE",
        "comment": "local estimate",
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


def test_pricing_endpoint_disabled_by_default(monkeypatch, clean_env):
    enable_flags(monkeypatch, pricing=False)
    aid, token, _ = create_assessment(clean_env, breakage_damage())
    res = client.get(
        f"/v3/assessment/{aid}/pricing",
        headers={"X-Assessment-Token": token},
    )
    assert res.status_code == 200
    body = res.json()
    assert body == {
        "assessment_id": aid,
        "enabled": False,
        "repair_cost": None,
        "note": "pricing_engine_disabled",
    }


def test_pricing_and_manual_price_require_hybrid_flag(monkeypatch, clean_env):
    aid, token, _ = create_assessment(clean_env, breakage_damage())
    res = client.get(f"/v3/assessment/{aid}/pricing", headers={"X-Assessment-Token": token})
    assert res.status_code == 503
    assert res.json()["detail"] == "hybrid_experimental_disabled"
    res = client.post(
        f"/v3/assessment/{aid}/manual-price",
        headers={"X-Assessment-Token": token},
        json=part_payload(),
    )
    assert res.status_code == 503


def test_pricing_and_manual_price_require_ownership_and_api_key(monkeypatch, clean_env):
    enable_flags(monkeypatch, pricing=True, api_key="secret-key")
    aid, token, _ = create_assessment(clean_env, breakage_damage())
    other_aid, other_token, _ = create_assessment(clean_env, breakage_damage())
    pricing_url = f"/v3/assessment/{aid}/pricing"
    manual_url = f"/v3/assessment/{aid}/manual-price"

    bad_key = client.get(pricing_url, headers={"X-API-Key": "wrong", "X-Assessment-Token": token})
    assert bad_key.status_code == 401
    assert bad_key.json()["detail"] == "invalid_api_key"

    no_token = client.get(pricing_url, headers={"X-API-Key": "secret-key"})
    assert no_token.status_code == 403
    assert no_token.json()["detail"] == "assessment_token_required"

    wrong_token = client.get(
        pricing_url,
        headers={"X-API-Key": "secret-key", "X-Assessment-Token": other_token},
    )
    assert wrong_token.status_code == 403
    assert wrong_token.json()["detail"] == "invalid_assessment_token"

    foreign_post = client.post(
        manual_url,
        headers={"X-API-Key": "secret-key", "X-Assessment-Token": other_token},
        json=part_payload(),
    )
    assert foreign_post.status_code == 403
    assert foreign_post.json()["detail"] == "invalid_assessment_token"
    # Foreign token must not write anything into the target assessment.
    entry = hitl_store.load_entry(aid, token, store_dir=clean_env / "hitl")
    assert entry["manual_prices"] == []
    # And unrelated assessment stays intact.
    assert other_aid != aid


def test_manual_part_price_add_edit_delete_recalculates(monkeypatch, clean_env):
    enable_flags(monkeypatch, pricing=True)
    aid, token, original_payload = create_assessment(clean_env, breakage_damage())
    headers = {"X-Assessment-Token": token}
    pricing_url = f"/v3/assessment/{aid}/pricing"
    manual_url = f"/v3/assessment/{aid}/manual-price"

    initial = client.get(pricing_url, headers=headers)
    assert initial.status_code == 200
    initial_body = initial.json()
    assert initial_body["enabled"] is True
    assert initial_body["manual_prices"] == []
    initial_est = initial_body["estimate"]
    assert initial_est["assessment_id"] == aid
    assert initial_est["confirmed_damages"][0]["damage_id"] == "d1"
    assert initial_est["confirmed_damages"][0]["vehicle_part"] == "front_bumper"
    initial_rep = scenario(initial_est, "REPLACE")
    initial_parts = initial_rep["cost_breakdown"]["parts"]
    assert initial_parts["low"] is None
    assert initial_parts["base"] is None
    assert initial_parts["high"] is None
    assert initial_parts["has_data"] is False
    assert initial_rep["final_total"] is None
    assert initial_rep["estimate_status"] != "COMPLETE_REFERENCE_ESTIMATE"
    missing_replace = [
        item for item in initial_rep["missing_items"] if item["operation"] == "replace_part"
    ]
    assert missing_replace
    assert missing_replace[0]["cost_kind"] == "part"
    missing_line = next(
        line for line in initial_rep["lines"] if line["operation"] == "replace_part"
    )
    assert missing_line["status"] == "MISSING_PRICE"
    assert missing_line["priced"] is None
    assert missing_line["cost_kind"] == "part"
    assert missing_line["operation_name"]

    # Add manual part price.
    added = client.post(manual_url, headers=headers, json=part_payload())
    assert added.status_code == 200
    saved = added.json()["manual_price"]
    mid = saved["manual_price_id"]
    assert saved["damage_id"] == "d1"
    assert saved["operation"] == "replace_part"
    assert saved["canonical_part"] == "front_bumper"
    assert saved["category"] == "part"
    assert saved["price"] == 25000.0
    assert saved["price_min"] == 25000.0
    assert saved["price_max"] == 25000.0
    assert saved["user_provided"] is True
    assert saved["verified"] is False
    assert saved["source"] == "user_provided"
    assert saved["observed_at"]

    raw_after_add = json.loads((clean_env / "hitl" / f"{aid}.json").read_text(encoding="utf-8"))
    assert raw_after_add["ai_result"] == original_payload
    assert [p["manual_price_id"] for p in raw_after_add["manual_prices"]] == [mid]

    after_add = client.get(pricing_url, headers=headers).json()
    assert len(after_add["manual_prices"]) == 1
    assert after_add["manual_prices"][0]["manual_price_id"] == mid
    est_added = after_add["estimate"]
    assert mid in est_added["manual_prices_used"]
    rep_added = scenario(est_added, "REPLACE")
    parts_added = rep_added["cost_breakdown"]["parts"]
    assert parts_added["has_data"] is True
    assert parts_added["low"]["amount"] == "25000.00"
    assert parts_added["base"]["amount"] == "25000.00"
    assert parts_added["high"]["amount"] == "25000.00"
    assert parts_added["priced_operations_count"] == 1
    assert rep_added["manual_prices_used"] == [mid]
    line_added = next(
        line for line in rep_added["lines"] if line["operation"] == "replace_part"
    )
    assert line_added["status"] == "PRICED_MANUAL"
    assert line_added["priced"]["low"]["amount"] == "25000.00"
    assert line_added["priced"]["base"]["amount"] == "25000.00"
    assert line_added["priced"]["high"]["amount"] == "25000.00"
    assert "manual_user_price_unverified" in line_added["priced"]["reason_codes"]
    source = line_added["priced"]["source"]
    assert source["user_provided"] is True
    assert source["verified"] is False
    assert source["manual_price_id"] == mid
    assert any(
        detail["manual_price_id"] == mid and detail["user_provided"] is True
        for detail in rep_added["source_details"]
    )
    assert all(
        not (item["operation"] == "replace_part")
        for item in rep_added["missing_items"]
    )
    assert rep_added["final_total"] is None

    # Edit the same record (ID preserved, no duplicate).
    edited = client.post(
        manual_url,
        headers=headers,
        json=part_payload(manual_price_id=mid, price=30000, comment="updated estimate"),
    )
    assert edited.status_code == 200
    saved_edit = edited.json()["manual_price"]
    assert saved_edit["manual_price_id"] == mid
    assert saved_edit["price"] == 30000.0
    assert saved_edit["comment"] == "updated estimate"

    after_edit = client.get(pricing_url, headers=headers).json()
    assert len(after_edit["manual_prices"]) == 1
    assert after_edit["manual_prices"][0]["price"] == 30000.0
    rep_edited = scenario(after_edit["estimate"], "REPLACE")
    parts_edited = rep_edited["cost_breakdown"]["parts"]
    assert parts_edited["low"]["amount"] == "30000.00"
    assert parts_edited["base"]["amount"] == "30000.00"
    line_edited = next(
        line for line in rep_edited["lines"] if line["operation"] == "replace_part"
    )
    assert line_edited["priced"]["low"]["amount"] == "30000.00"
    assert line_edited["priced"]["source"]["comment"] == "updated estimate"

    raw_after_edit = json.loads((clean_env / "hitl" / f"{aid}.json").read_text(encoding="utf-8"))
    assert raw_after_edit["ai_result"] == original_payload
    assert len(raw_after_edit["manual_prices"]) == 1

    # Delete on foreign token must not delete.
    foreign_delete = client.delete(
        f"{manual_url}/{mid}",
        headers={"X-Assessment-Token": "not-the-owner-token"},
    )
    assert foreign_delete.status_code == 403
    assert foreign_delete.json()["detail"] == "invalid_assessment_token"

    deleted = client.delete(f"{manual_url}/{mid}", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json() == {"assessment_id": aid, "deleted": mid}

    after_delete = client.get(pricing_url, headers=headers).json()
    assert after_delete["manual_prices"] == []
    rep_after_delete = scenario(after_delete["estimate"], "REPLACE")
    parts_after_delete = rep_after_delete["cost_breakdown"]["parts"]
    assert parts_after_delete["low"] is None
    assert parts_after_delete["has_data"] is False
    assert any(
        item["operation"] == "replace_part"
        for item in rep_after_delete["missing_items"]
    )
    line_after_delete = next(
        line for line in rep_after_delete["lines"] if line["operation"] == "replace_part"
    )
    assert line_after_delete["status"] == "MISSING_PRICE"
    raw_after_delete = json.loads((clean_env / "hitl" / f"{aid}.json").read_text(encoding="utf-8"))
    assert raw_after_delete["ai_result"] == original_payload
    assert raw_after_delete["manual_prices"] == []

    # Deleting again returns a controlled 422 (not 500).
    repeat_delete = client.delete(f"{manual_url}/{mid}", headers=headers)
    assert repeat_delete.status_code == 422
    assert repeat_delete.json()["detail"] == "manual_price_not_found"


def test_manual_labor_price_supports_fixed_and_from_price(monkeypatch, clean_env):
    enable_flags(monkeypatch, pricing=True)
    aid, token, original_payload = create_assessment(clean_env, scratch_damage())
    headers = {"X-Assessment-Token": token}
    pricing_url = f"/v3/assessment/{aid}/pricing"
    manual_url = f"/v3/assessment/{aid}/manual-price"

    added = client.post(manual_url, headers=headers, json=labor_payload(price=5000))
    assert added.status_code == 200
    mid = added.json()["manual_price"]["manual_price_id"]

    body = client.get(pricing_url, headers=headers).json()
    repair = scenario(body["estimate"], "REPAIR")
    labor = repair["cost_breakdown"]["labor"]
    assert labor["has_data"] is True
    assert labor["low"]["amount"] == "5000.00"
    assert labor["base"]["amount"] == "5000.00"
    assert labor["high"]["amount"] == "5000.00"
    paint_line = next(line for line in repair["lines"] if line["operation"] == "paint_element")
    assert paint_line["status"] == "PRICED_MANUAL"
    assert paint_line["cost_kind"] == "labor"
    assert mid in repair["manual_prices_used"]

    # Change to FROM_PRICE: lower bound only, no invented base/high.
    edited = client.post(
        manual_url,
        headers=headers,
        json=labor_payload(
            manual_price_id=mid,
            price=4000,
            price_type="FROM_PRICE",
            comment="from price only",
        ),
    )
    assert edited.status_code == 200
    saved = edited.json()["manual_price"]
    assert saved["price_type"] == "FROM_PRICE"
    assert saved["price"] == 4000.0
    assert saved["price_min"] == 4000.0
    assert saved["price_max"] is None

    body_from = client.get(pricing_url, headers=headers).json()
    repair_from = scenario(body_from["estimate"], "REPAIR")
    paint_from = next(line for line in repair_from["lines"] if line["operation"] == "paint_element")
    assert paint_from["status"] == "PRICED_MANUAL"
    assert paint_from["priced"]["price_type"] == "FROM_PRICE"
    assert paint_from["priced"]["low"]["amount"] == "4000.00"
    assert paint_from["priced"]["base"] is None
    assert paint_from["priced"]["high"] is None
    labor_from = repair_from["cost_breakdown"]["labor"]
    assert labor_from["low"]["amount"] == "4000.00"
    assert labor_from["base"] is None
    assert labor_from["high"] is None
    assert repair_from["final_total"] is None
    assert repair_from["estimate_status"] != "COMPLETE_REFERENCE_ESTIMATE"
    # Existing scenarios still carry metadata for the same stored record.
    assert body_from["manual_prices"][0]["price_type"] == "FROM_PRICE"
    raw = json.loads((clean_env / "hitl" / f"{aid}.json").read_text(encoding="utf-8"))
    assert raw["ai_result"] == original_payload
    assert len(raw["manual_prices"]) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"price": 0},
        {"price": -100},
        {"price": "abc"},
        {"price": "nan"},
        {"price": "inf"},
        {"price": 100000001},
        {"price": True},
        {"price": None, "amount": None},
        {"price_type": "RANGE_PRICE", "price_max": None},
        {"price_type": "RANGE_PRICE", "price": 5000, "price_max": 4000},
        {"price_type": "RANGE_PRICE", "price": 5000, "price_max": "nan"},
        {"price_type": "UNKNOWN"},
        {"currency": "USD"},
        {"category": "other"},
        {"operation": "not_a_real_operation"},
        {"canonical_part": "not_a_real_part"},
        {"manual_price_id": "bad id!"},
        {"manual_price_id": "a" * 65},
    ],
)
def test_invalid_manual_price_is_rejected_without_mutation(
    monkeypatch, clean_env, overrides
):
    enable_flags(monkeypatch, pricing=True)
    aid, token, original_payload = create_assessment(clean_env, breakage_damage())
    headers = {"X-Assessment-Token": token}
    payload = part_payload(**overrides)
    res = client.post(
        f"/v3/assessment/{aid}/manual-price",
        headers=headers,
        json=payload,
    )
    assert res.status_code == 422
    assert res.json()["detail"] == "invalid_manual_price"

    body = client.get(f"/v3/assessment/{aid}/pricing", headers=headers).json()
    assert body["manual_prices"] == []
    raw = json.loads((clean_env / "hitl" / f"{aid}.json").read_text(encoding="utf-8"))
    assert raw["manual_prices"] == []
    assert raw["ai_result"] == copy.deepcopy(original_payload)


def test_invalid_manual_price_does_not_leak_validation_details(monkeypatch, clean_env):
    enable_flags(monkeypatch, pricing=True)
    aid, token, _ = create_assessment(clean_env, breakage_damage())
    res = client.post(
        f"/v3/assessment/{aid}/manual-price",
        headers={"X-Assessment-Token": token},
        json=part_payload(price="not-a-number", operation="unknown_operation"),
    )
    assert res.status_code == 422
    assert res.json() == {"detail": "invalid_manual_price"}


def test_engine_breakdown_and_manual_price_metadata():
    assessment = make_payload(breakage_damage())
    est = build_repair_cost_estimate(
        assessment,
        manual_prices=[
            {
                "manual_price_id": "mp1",
                "damage_id": "d1",
                "operation": "replace_part",
                "canonical_part": "front_bumper",
                "category": "part",
                "price": 25000,
                "price_type": "FIXED_PRICE",
                "observed_at": "2026-12-27",
                "comment": "user estimate",
            }
        ],
    )
    rep = scenario(est, "REPLACE")
    assert rep["cost_breakdown"]["parts"]["low"]["amount"] == "25000.00"
    assert rep["cost_breakdown"]["parts"]["base"]["amount"] == "25000.00"
    assert rep["cost_breakdown"]["parts"]["high"]["amount"] == "25000.00"
    assert rep["cost_breakdown"]["parts"]["has_data"] is True
    assert rep["cost_breakdown"]["materials"]["has_data"] is False
    assert rep["cost_breakdown"]["materials"]["low"] is None
    assert rep["cost_breakdown"]["labor"]["low"] is None
    # Missing prices are counted, not converted into zero amounts.
    for bucket in ("labor", "parts", "materials"):
        summary = rep["cost_breakdown"][bucket]
        if not summary["has_data"]:
            assert summary["low"] is None
            assert summary["base"] is None
            assert summary["high"] is None
    assert rep["manual_prices_used"] == ["mp1"]
    assert est["manual_prices_used"] == ["mp1"]
    assert any(
        detail["manual_price_id"] == "mp1"
        and detail["user_provided"] is True
        and detail["verified"] is False
        and detail["source"] == "user_provided"
        for detail in rep["source_details"]
    )
    repair = scenario(est, "REPAIR")
    assert "mp1" not in repair["manual_prices_used"]
    assert est["estimate_status"] != "COMPLETE_REFERENCE_ESTIMATE"
    for s in est["repair_vs_replace"]:
        assert s["final_total"] is None
        assert "cost_breakdown" in s
        assert "source_details" in s


def test_engine_missing_part_price_is_not_zero_and_marks_incomplete():
    assessment = make_payload(breakage_damage())
    est = build_repair_cost_estimate(assessment)
    rep = scenario(est, "REPLACE")
    assert rep["cost_breakdown"]["parts"]["low"] is None
    assert rep["cost_breakdown"]["parts"]["base"] is None
    assert rep["cost_breakdown"]["parts"]["high"] is None
    assert rep["cost_breakdown"]["parts"]["has_data"] is False
    missing = [item for item in rep["missing_items"] if item["operation"] == "replace_part"]
    assert missing and missing[0]["cost_kind"] == "part"
    assert missing[0]["reason"] == "no_matching_price_reference"
    assert rep["final_total"] is None
    assert rep["estimate_status"] != "COMPLETE_REFERENCE_ESTIMATE"
    assert est["estimate_status"] != "COMPLETE_REFERENCE_ESTIMATE"
    assert rep["lines"]
    for line in rep["lines"]:
        if line["status"] == "MISSING_PRICE":
            assert line["priced"] is None


def test_engine_range_manual_price_does_not_guess_midpoint():
    assessment = make_payload(scratch_damage())
    est = build_repair_cost_estimate(
        assessment,
        manual_prices=[
            {
                "manual_price_id": "mp-range",
                "damage_id": "d2",
                "operation": "paint_element",
                "canonical_part": "front_door",
                "category": "labor",
                "price": 4000,
                "price_min": 4000,
                "price_max": 6000,
                "price_type": "RANGE_PRICE",
            }
        ],
    )
    repair = scenario(est, "REPAIR")
    paint = next(line for line in repair["lines"] if line["operation"] == "paint_element")
    assert paint["priced"]["low"]["amount"] == "4000.00"
    assert paint["priced"]["base"] is None
    assert paint["priced"]["high"]["amount"] == "6000.00"
    labor = repair["cost_breakdown"]["labor"]
    assert labor["low"]["amount"] == "4000.00"
    assert labor["base"] is None
    assert labor["high"]["amount"] == "6000.00"
    assert repair["final_total"] is None
    assert "mp-range" in repair["manual_prices_used"]


def test_engine_mixed_from_and_fixed_bounds_do_not_invert():
    assessment = make_payload(scratch_damage())
    est = build_repair_cost_estimate(
        assessment,
        manual_prices=[
            {
                "manual_price_id": "mp-from",
                "damage_id": "d2",
                "operation": "surface_repair",
                "canonical_part": "front_door",
                "category": "labor",
                "price": 3000,
                "price_type": "FROM_PRICE",
            },
            {
                "manual_price_id": "mp-fixed",
                "damage_id": "d2",
                "operation": "paint_element",
                "canonical_part": "front_door",
                "category": "labor",
                "price": 5000,
                "price_type": "FIXED_PRICE",
            },
        ],
    )
    repair = scenario(est, "REPAIR")
    labor = repair["cost_breakdown"]["labor"]
    # FROM line has no upper/base bound, so mixing it with FIXED must not
    # produce an inverted range (low > high) or claim a complete base sum.
    assert labor["low"]["amount"] == "8000.00"
    assert labor["base"] is None
    assert labor["high"] is None
    subtotal = repair["known_subtotal"]
    assert subtotal["low"]["amount"] == "8000.00"
    assert subtotal["base"] is None
    assert subtotal["high"] is None
    assert repair["estimate_status"] != "COMPLETE_REFERENCE_ESTIMATE"
    assert repair["final_total"] is None
