"""P1.1 pricing foundation tests (offline, synthetic)."""
from __future__ import annotations

import json

import pytest

from hybrid_contract import VehicleInfoInput
from pricing_catalog import (
    CANONICAL_PARTS,
    PartCatalogRecord,
    evaluate_applicability,
    normalize_article,
    normalize_oem_number,
    normalize_part,
)
from pricing_foundation import freshness_from_observed, get_source, get_source_register
from pricing_market import build_market_value_contract
from pricing_operations import apply_double_counting_guardrails, guard_bundled_price, suggest_operations_for_damage
from pricing_prep import build_pricing_prep
from pricing_providers import LocalReferenceProvider, NotConfiguredProvider, build_default_provider_registry, provider_lookup
from pricing_reference_data import default_reference_records, synthetic_reference_records, verified_reference_records


def test_vehicle_identity_accepts_partial_data_and_no_guessing():
    v = VehicleInfoInput(make="Toyota", model="Camry", year=2020)
    assert v.make == "Toyota"
    assert v.generation is None
    assert v.vin is None
    assert v.trim is None
    # extra unknown fields are not guessed; only provided remain
    dumped = v.model_dump()
    assert dumped["generation"] is None
    assert dumped["restyle"] is None


def test_vehicle_identity_backward_compatible_modification():
    v = VehicleInfoInput(make="Lada", model="Vesta", modification="1.6")
    assert v.modification == "1.6"
    assert v.model_dump()["modification"] == "1.6"


def test_canonical_parts_and_aliases():
    assert normalize_part("front_left_door") == "front_door"
    assert normalize_part("rear_bumper") == "back_bumper"
    assert normalize_part("tailgate") == "trunk_or_tailgate"
    assert normalize_part("unknown_thing") == "unknown"
    assert "front_bumper" in CANONICAL_PARTS


def test_article_and_oem_normalization():
    assert normalize_article(" 52119-0x946 ") == "521190X946"
    assert normalize_oem_number("st-tyl6-000-d0") == "STTYL6000D0"
    assert normalize_article(None) is None


def test_applicability_confirmed_likely_mismatch_unknown():
    rec = PartCatalogRecord(
        canonical_part="front_bumper",
        raw_part_name="front_bumper",
        vehicle_compatibility={"make": "Toyota", "model": "Camry", "generation": "XV70", "year_from": 2017, "year_to": 2021},
        oem_number="52119-0X946",
        condition="OEM_NEW",
        source="synthetic_reference",
    )
    ok = evaluate_applicability(rec, {"make": "Toyota", "model": "Camry", "generation": "XV70", "year": 2018})
    assert ok["status"] == "confirmed"
    assert ok["requires_manual_confirmation"] is False

    likely = evaluate_applicability(rec, {"make": "Toyota", "model": "Camry", "year": 2018})
    assert likely["status"] in {"likely", "confirmed"}
    assert likely["requires_manual_confirmation"] is True

    mismatch = evaluate_applicability(rec, {"make": "Toyota", "model": "Camry", "generation": "XV40", "year": 2010})
    assert mismatch["status"] == "mismatch"
    assert mismatch["requires_manual_confirmation"] is True

    unknown = evaluate_applicability(PartCatalogRecord("front_bumper", "front_bumper", {}), None)
    assert unknown["status"] == "unknown"


def test_source_register_has_required_fields_and_statuses():
    reg = get_source_register()
    assert len(reg) >= 6
    ids = {r["source_id"] for r in reg}
    assert {"rsa", "rossko", "zzap", "autopiter", "autoru", "drom"}.issubset(ids)
    for row in reg:
        for key in ["name", "url", "purpose", "official_api", "data_formats", "auth_required", "free_access",
                    "rate_limits", "automation_constraints", "attribution_required", "license_notes",
                    "commercial_rights", "checked_at", "integration_status", "confirmed_facts", "assumptions"]:
            assert key in row
    assert get_source("rossko")["integration_status"] in {"not_configured", "reference_only", "configured", "ready", "blocked"}


def test_provider_not_configured():
    p = NotConfiguredProvider("rossko", "part")
    res = p.get_part_prices({"canonical_part": "front_bumper"})
    assert res["status"] == "not_configured"
    assert res["items"] == []
    assert res["freshness"] == "unavailable"


def test_local_reference_provider_returns_synthetic_fixture_and_no_fake_zero():
    provider = LocalReferenceProvider(synthetic_reference_records())
    res = provider.get_part_prices({"canonical_part": "front_bumper", "region": "Москва", "vehicle": {"make": "Toyota", "model": "Camry", "generation": "XV70", "year": 2018}})
    assert res["status"] == "ok"
    assert len(res["items"]) >= 1
    for item in res["items"]:
        # no fake zeros
        assert item.get("price") != 0
        assert item["currency"] == "RUB"
        assert item["freshness"] in {"demo_only", "reference_only", "fresh", "stale"}
        assert "source" in item and "observed_at" in item
        assert "applicability" in item


def test_local_reference_provider_unavailable_when_missing():
    provider = LocalReferenceProvider(synthetic_reference_records())
    res = provider.get_part_prices({"canonical_part": "roof", "region": "Владивосток"})
    assert res["status"] == "unavailable"
    assert res["items"] == []


def test_freshness_rules():
    assert freshness_from_observed("2026-05-01", today=__import__("datetime").date(2026, 5, 13)) == "fresh"
    assert freshness_from_observed("2025-01-01", today=__import__("datetime").date(2026, 5, 13)) == "stale"
    assert freshness_from_observed(None) == "unavailable"
    assert freshness_from_observed("bad-date") == "unavailable"


def test_registry_fallback_and_lookup():
    reg = build_default_provider_registry(synthetic_reference_records())
    assert "local_reference" in reg["parts"]
    assert "rossko" in reg["parts"]
    rossko = provider_lookup(reg, "parts", "rossko")
    assert rossko.get_part_prices({})["status"] == "not_configured"
    local = provider_lookup(reg, "parts", "local_reference")
    assert local.get_labor_rates({"operation": "paint_element", "region": "Москва"})["status"] == "ok"
    unknown = provider_lookup(reg, "parts", "missing")
    assert unknown.get_part_prices({})["status"] == "not_configured"


def test_duplicate_offers_do_not_become_truth():
    # Two offers for same part should both be returned; caller must not treat as single truth.
    provider = LocalReferenceProvider(synthetic_reference_records())
    res = provider.get_part_prices({"canonical_part": "front_bumper", "region": "Москва"})
    assert len(res["items"]) >= 2
    prices = [i["record_id"] for i in res["items"]]
    assert len(prices) == len(set(prices))


def test_double_counting_paint_and_remove_install():
    ops = []
    # two scratches same door/side -> paint should dedupe
    ops += suggest_operations_for_damage({"damage_id": "d1", "damage_type": "scratch", "vehicle_part": "front_door", "side": "left"})
    ops += suggest_operations_for_damage({"damage_id": "d2", "damage_type": "scratch", "vehicle_part": "front_door", "side": "left"})
    # remove/install duplication
    ops.append({"damage_id": "d3", "vehicle_part": "front_bumper", "side": "unspecified", "operation": "remove_install"})
    ops.append({"damage_id": "d4", "vehicle_part": "front_bumper", "side": "unspecified", "operation": "remove_install"})
    guarded = apply_double_counting_guardrails(ops)
    paint_ops = [o for o in guarded["operations"] if (o.get("operation_code") or o.get("operation")) in {"paint_element", "local_painting"} and o["vehicle_part"] == "front_door"]
    assert len(paint_ops) == 1
    ri = [o for o in guarded["operations"] if (o.get("operation_code") or o.get("operation")) == "remove_install" and o["vehicle_part"] == "front_bumper"]
    assert len(ri) == 1
    assert "deduped_repeated_paint_same_part_side" in guarded["reason_codes"]
    assert "deduped_repeated_remove_install_same_part" in guarded["reason_codes"]


def test_repair_vs_replace_alternative():
    ops = suggest_operations_for_damage({"damage_id": "d1", "damage_type": "crack", "vehicle_part": "front_bumper", "side": "unspecified"})
    guarded = apply_double_counting_guardrails(ops)
    assert any(a["type"] == "repair_vs_replace" for a in guarded["alternatives"])
    assert "repair_replace_are_alternatives" in guarded["reason_codes"]


def test_bundled_price_does_not_double_count():
    items = [
        {"name": "paint_bundle", "pricing_mode": "bundled", "price": 15000},
        {"name": "labor", "pricing_mode": "separate", "included_in_bundled": True, "price": 8000},
        {"name": "materials", "pricing_mode": "separate", "included_in_bundled": True, "price": 3000},
        {"name": "extra", "pricing_mode": "separate", "included_in_bundled": False, "price": 1000},
    ]
    res = guard_bundled_price(items)
    names = [i["name"] for i in res["items"]]
    assert "paint_bundle" in names
    assert "extra" in names
    assert "labor" not in names
    assert "materials" not in names
    assert "excluded_included_item_due_to_bundled_price" in res["reason_codes"]


def test_pricing_prep_keeps_p10_contract_and_adds_p11_foundation():
    assessment = {
        "vehicle": {"make": "Toyota", "model": "Camry", "year": 2020, "generation": "XV70", "region": "Москва"},
        "photos": [
            {"photo_id": "p1", "primary_findings": [
                {"damage_id": "d1", "vehicle_part": "front_bumper", "damage_type": "scratch", "side": "unspecified", "confidence_status": "probable"},
                {"damage_id": "d2", "vehicle_part": "front_bumper", "damage_type": "scratch", "side": "unspecified", "confidence_status": "probable"},
            ], "additional_candidates": [], "conflicts": []}
        ]
    }
    prep = build_pricing_prep(assessment)
    # P1.0 keys
    assert prep["repair_cost"] is None
    assert prep["needs_additional_diagnostics"] is True
    assert prep["note"] == "pricing_engine_not_implemented_no_prices_or_norm_hours"
    assert len(prep["confirmed_damages"]) == 2
    # P1.1 additive
    assert prep["pricing_foundation"]["version"] == "p11.pricing_foundation.v1"
    assert prep["pricing_foundation"]["scenarios"]["supported"] == ["ECONOMY", "STANDARD", "OEM"]
    assert prep["pricing_foundation"]["market_value_contract"]["status"] == "contract_only"
    # no invented prices
    serialized = json.dumps(prep, ensure_ascii=False).lower()
    for forbidden in ("rub", "labor", "labour", "material_cost", "material cost"):
        assert forbidden not in serialized


def test_market_value_contract_damaged_basis_guardrail():
    c = build_market_value_contract(
        comparables=[{"source": "manual", "observed_at": "2026-05-01", "damaged": True, "asking_price": 1000000}],
        basis="DAMAGED_COMPARABLES",
    )
    assert "do_not_subtract_repair_cost_again_when_basis_already_damaged" in c["guardrails"]
    assert c["summary"]["damaged_count"] == 1


def test_verified_reference_dataset_is_reference_only_and_separated():
    # P1.1.1: real public reference observations exist, but remain reference-only
    # (not confirmed commercial offers) and are separated from synthetic fixtures.
    real = verified_reference_records()
    assert len(real) > 0
    assert all(r.get('synthetic') is False for r in real)
    assert all(r.get('freshness') == 'reference_only' for r in real)
    assert all('rights_unconfirmed' in str(r.get('legal_status')) for r in real)
    assert all(r.get('source_url') for r in real)
    assert all(r.get('observed_at') for r in real)
    # synthetic remains separate
    synth = default_reference_records(include_synthetic=True)
    assert len(synth) == len(real) + len([r for r in synth if r.get('synthetic')])
    assert any(r.get('synthetic') is True for r in synth)


def test_synthetic_records_marked_as_demo_only():
    for rec in synthetic_reference_records():
        assert rec["synthetic"] is True
        assert rec["legal_status"] == "synthetic_fixture"
        assert rec["freshness"] == "demo_only"


def test_malformed_input_handling():
    assert normalize_part(None) == "unknown"
    assert normalize_article("") is None
    p = LocalReferenceProvider(synthetic_reference_records())
    res = p.get_part_prices(None)  # type: ignore[arg-type]
    assert res["status"] in {"ok", "unavailable"}


def test_pricing_prep_excludes_rejected_and_handles_missing_fields():
    assessment = {
        "photos": [
            {"primary_findings": [
                {"damage_id": "d1", "vehicle_part": "hood", "damage_type": "dent", "confidence_status": "rejected"},
                {"damage_id": "d2", "vehicle_part": "hood", "damage_type": "dent", "confidence_status": "probable", "user_status": "rejected_by_user"},
                {"damage_id": "d3", "vehicle_part": None, "damage_type": None},
            ], "additional_candidates": [], "conflicts": []}
        ]
    }
    prep = build_pricing_prep(assessment)
    ids = [d["damage_id"] for d in prep["confirmed_damages"]]
    assert "d1" not in ids
    assert "d2" not in ids
    assert "d3" in ids
    assert prep["confirmed_damages"][0]["vehicle_part"] == "unknown"
