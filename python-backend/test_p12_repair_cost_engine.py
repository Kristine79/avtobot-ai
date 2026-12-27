"""P1.2 deterministic repair cost engine tests (offline)."""
from __future__ import annotations

from decimal import Decimal

from repair_cost_engine import build_repair_cost_estimate


def _assessment(damages, *, vehicle=None, manual_prices=None):
    return {
        "assessment_id": "a1",
        "vehicle": vehicle or {"region": "Москва", "city": "Москва"},
        "photos": [{"photo_id": "p1", "primary_findings": damages, "additional_candidates": [], "conflicts": []}],
        "manual_prices": manual_prices or [],
    }


def test_from_price_bumper_paint_partial_not_final():
    est = build_repair_cost_estimate(_assessment([
        {"damage_id": "d1", "vehicle_part": "front_bumper", "damage_type": "scratch", "side": "unspecified", "confidence_status": "probable"}
    ]))
    repair = est["repair_vs_replace"][0]
    assert repair["scenario"] == "REPAIR"
    assert repair["estimate_status"] in {"PARTIAL_ESTIMATE", "DIAGNOSTIC_REQUIRED"}
    # should have a priced line with lower bound only (from 10500)
    priced = [l for l in repair["lines"] if l.get("priced")]
    assert priced
    any_from = False
    for l in priced:
        p = l["priced"]
        if p["price_type"] == "FROM_PRICE":
            any_from = True
            assert p["low"]["amount"] == "10500.00"
            assert p["base"] is None
            assert p["high"] is None
    assert any_from
    assert repair["final_total"] is None


def test_missing_part_price_marks_incomplete():
    est = build_repair_cost_estimate(_assessment([
        {"damage_id": "d1", "vehicle_part": "front_bumper", "damage_type": "breakage", "side": "unspecified", "confidence_status": "probable"}
    ]))
    # replacement scenario should be missing part price
    rep = [s for s in est["repair_vs_replace"] if s["scenario"] == "REPLACE"][0]
    assert rep["estimate_status"] in {"PARTIAL_ESTIMATE", "UNAVAILABLE", "DIAGNOSTIC_REQUIRED"}
    assert rep["coverage"]["unpriced_operations_count"] >= 1
    assert rep["missing_items"]


def test_manual_user_price_used_and_marked_unverified():
    est = build_repair_cost_estimate(_assessment(
        [{"damage_id": "d1", "vehicle_part": "front_bumper", "damage_type": "breakage", "side": "unspecified", "confidence_status": "probable"}],
        manual_prices=[{"damage_id": "d1", "operation": "replace_part", "canonical_part": "front_bumper", "price": 25000, "price_type": "FIXED_PRICE", "source": "user_provided"}],
    ))
    rep = [s for s in est["repair_vs_replace"] if s["scenario"] == "REPLACE"][0]
    manual_lines = [l for l in rep["lines"] if l["status"] == "PRICED_MANUAL"]
    assert manual_lines
    assert "manual_user_price_unverified" in manual_lines[0]["priced"]["reason_codes"]


def test_duplicate_operations_deduped():
    est = build_repair_cost_estimate(_assessment([
        {"damage_id": "d1", "vehicle_part": "front_door", "damage_type": "scratch", "side": "left", "confidence_status": "probable"},
        {"damage_id": "d2", "vehicle_part": "front_door", "damage_type": "scratch", "side": "left", "confidence_status": "probable"},
    ]))
    repair = est["repair_vs_replace"][0]
    paint_lines = [l for l in repair["lines"] if l["operation"] in {"paint_element", "local_painting"}]
    assert len(paint_lines) == 1
    assert "deduped_repeated_paint_same_part_side" in est["double_counting_guardrails"]["reason_codes"]


def test_deterministic_same_input_same_output():
    a = _assessment([
        {"damage_id": "d1", "vehicle_part": "front_bumper", "damage_type": "dent", "side": "unspecified", "confidence_status": "probable"}
    ])
    e1 = build_repair_cost_estimate(a)
    e2 = build_repair_cost_estimate(a)
    assert e1 == e2


def test_region_fallback_warning_or_missing():
    # Kaluga has materials; ask for unavailable part in unknown region
    est = build_repair_cost_estimate(_assessment(
        [{"damage_id": "d1", "vehicle_part": "roof", "damage_type": "breakage", "side": "unspecified", "confidence_status": "probable"}],
        vehicle={"region": "Владивосток", "city": "Владивосток"},
    ))
    rep = [s for s in est["repair_vs_replace"] if s["scenario"] == "REPLACE"][0]
    assert rep["estimate_status"] in {"PARTIAL_ESTIMATE", "UNAVAILABLE", "DIAGNOSTIC_REQUIRED"}
    assert rep["missing_items"] or any(l.get("status") == "MISSING_PRICE" for l in rep["lines"])


def test_no_fake_zero_for_missing():
    est = build_repair_cost_estimate(_assessment(
        [{"damage_id": "d1", "vehicle_part": "roof", "damage_type": "breakage", "side": "unspecified", "confidence_status": "probable"}],
        vehicle={"region": "Владивосток"},
    ))
    rep = [s for s in est["repair_vs_replace"] if s["scenario"] == "REPLACE"][0]
    # no final total invented
    assert rep["final_total"] is None
    # known subtotal should not be a fake zero total; missing means base/high may be None
    ks = rep["known_subtotal"]
    assert ks["base"] is None or ks["high"] is None or rep["coverage"]["unpriced_operations_count"] > 0


def test_local_reference_loader_missing_file_returns_empty():
    from pricing_reference_data import _load_local_json_records
    from pathlib import Path
    assert _load_local_json_records(Path('Z:/definitely-missing-file.json')) == []


def test_engine_decimal_quantization():
    est = build_repair_cost_estimate(_assessment([
        {"damage_id": "d1", "vehicle_part": "front_bumper", "damage_type": "scratch", "side": "unspecified", "confidence_status": "probable"}
    ]))
    repair = est["repair_vs_replace"][0]
    for line in repair["lines"]:
        priced = line.get("priced")
        if priced and priced.get("low"):
            assert priced["low"]["amount"].count(".") == 1
            assert len(priced["low"]["amount"].split(".")[1]) == 2

