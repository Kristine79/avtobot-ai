"""P1.1.1 real reference data + import tests (offline)."""
from __future__ import annotations

import json

import pytest
from pricing_import import import_price_records
from pricing_providers import LocalReferenceProvider
from pricing_reference_data import (
    LOCAL_REFERENCE_OBSERVATIONS_PATH,

    FIXED_PRICE,
    FROM_PRICE,
    HOURLY_FROM_PRICE,
    RANGE_PRICE,
    default_reference_records,
    real_reference_observations,
    synthetic_reference_records,
)

pytestmark = pytest.mark.skipif(not LOCAL_REFERENCE_OBSERVATIONS_PATH.exists(), reason="local restricted reference observations not present (forward-fix: gitignored)")


def test_real_observations_have_required_provenance_and_semantics():
    recs = real_reference_observations()
    assert len(recs) >= 20
    for r in recs:
        assert r["synthetic"] is False
        assert r["source_url"].startswith("http")
        assert r["source_name"]
        assert r["region"]
        assert r["observed_at"]
        assert r["currency"] == "RUB"
        assert r["price_type"] in {FROM_PRICE, FIXED_PRICE, RANGE_PRICE, HOURLY_FROM_PRICE}
        assert r["verification_method"]
        assert r["verification_status"]
        assert r["legal_status"]
        # no fake zero
        for k in ("price", "price_min", "price_max"):
            assert r.get(k) != 0
        # semantics
        if r["price_type"] == FROM_PRICE:
            assert r["price_min"] is not None
            assert r["price_max"] is None
            assert r["price"] is None
        if r["price_type"] == RANGE_PRICE:
            assert r["price_min"] is not None and r["price_max"] is not None
            assert r["price_min"] <= r["price_max"]
        if r["price_type"] == FIXED_PRICE:
            assert r["price"] is not None


def test_synthetic_isolated_from_real():
    real = real_reference_observations()
    synth = synthetic_reference_records()
    real_ids = {r["record_id"] for r in real}
    synth_ids = {r["record_id"] for r in synth}
    assert real_ids.isdisjoint(synth_ids)
    assert all(r["synthetic"] is True for r in synth)
    assert all(r.get("legal_status") == "synthetic_fixture" for r in synth)


def test_local_provider_real_queries_requested():
    p = LocalReferenceProvider(default_reference_records(include_synthetic=False))

    r = p.get_labor_rates({"region": "Москва", "operation": "paint_element", "canonical_part": "front_bumper"})
    assert r["status"] == "ok"
    assert any(i["record_id"] == "real-japauto-paint-bumper" and i["price_type"] == FROM_PRICE for i in r["items"])

    r = p.get_labor_rates({"region": "Калуга", "canonical_part": "fender"})
    assert r["status"] == "ok"
    ids = {i["record_id"] for i in r["items"]}
    assert "real-autorama-paint-new-removable-front-fender" in ids

    r = p.get_material_prices({"region": "Калуга"})
    assert r["status"] == "ok"
    assert len(r["items"]) >= 2
    assert all(i["kind"] == "material" for i in r["items"])

    r = p.get_labor_rates({"city": "Новосибирск", "operation": "paint_element_bundled", "canonical_part": "front_door"})
    assert r["status"] == "ok"
    assert any(i["record_id"] == "real-54kuzovnsk-paint-door-full" for i in r["items"])
    assert any(i.get("bundled") is True for i in r["items"])


def test_unavailable_price_and_unknown_materials():
    p = LocalReferenceProvider(default_reference_records(include_synthetic=False))
    r = p.get_part_prices({"region": "Москва", "canonical_part": "roof"})
    assert r["status"] == "unavailable"
    assert r["items"] == []

    # unknown materials flagged
    m = p.get_labor_rates({"region": "Москва", "operation": "paint_element", "canonical_part": "front_bumper"})
    assert m["items"][0]["materials_included"] == "unknown"


def test_bundled_not_mixed_and_from_price_semantics():
    recs = {r["record_id"]: r for r in real_reference_observations()}
    bumper = recs["real-japauto-paint-bumper"]
    bundled = recs["real-japauto-paint-one-element-bundled"]
    assert bumper["price_type"] == FROM_PRICE
    assert bumper["materials_included"] == "unknown"
    assert bundled["price_type"] == FROM_PRICE
    assert bundled["materials_included"] is True
    assert bundled["bundled"] is True
    assert bundled["source_url"] != bumper["source_url"]


def test_import_validation_dry_run_and_dedupe(tmp_path):
    good = {
        "source_name": "Manual",
        "source_url": "https://example.com/price",
        "observed_at": "2026-05-13",
        "region": "Москва",
        "operation": "paint_element",
        "canonical_part": "front_bumper",
        "currency": "RUB",
        "price_type": "FROM_PRICE",
        "price_min": 1000,
        "legal_status": "manual_reference",
        "verification_method": "manual",
    }
    bad = {"source_name": "X", "source_url": "u", "observed_at": "2026-05-13", "region": "Msk", "operation": "x", "currency": "RUB", "price_type": "FROM_PRICE", "legal_status": "x", "verification_method": "manual"}  # missing price_min
    p = tmp_path / "prices.json"
    p.write_text(json.dumps([good, bad, good]), encoding="utf-8")
    res = import_price_records(p, dry_run=True, existing=[])
    assert res["status"] == "dry_run"
    assert res["accepted_count"] == 1
    assert res["rejected_count"] == 1
    assert res["duplicate_count"] == 1
    assert res["accepted"][0]["provenance"]["source_url"] == "https://example.com/price"
