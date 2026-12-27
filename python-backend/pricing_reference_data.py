"""Reference/synthetic pricing data for P1.1/P1.1.1.

IMPORTANT:
- Synthetic fixtures are explicitly marked and must never be presented as real market data.
- Real reference observations are NOT stored in tracked code (rights unconfirmed).
  Forward-fix (P1.2.1): loader reads local gitignored JSON if present.
- Legal reuse/publication rights may be restricted; keep local research/demo use only
  unless rights are confirmed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Price semantics
FROM_PRICE = "FROM_PRICE"
FIXED_PRICE = "FIXED_PRICE"
RANGE_PRICE = "RANGE_PRICE"
HOURLY_FROM_PRICE = "HOURLY_FROM_PRICE"

LOCAL_REFERENCE_OBSERVATIONS_PATH = Path(__file__).resolve().parent / ".local" / "pricing_reference_observations.json"
EXAMPLE_REFERENCE_OBSERVATIONS_PATH = Path(__file__).resolve().parent / "pricing_reference_observations.example.json"


def synthetic_reference_records() -> list[dict[str, Any]]:
    """Small deterministic synthetic fixtures for offline tests/demos."""
    return [
        {
            "record_id": "syn-labor-mow-001",
            "kind": "labor",
            "synthetic": True,
            "source": "synthetic_reference",
            "source_name": "Synthetic fixture",
            "source_url": None,
            "observed_at": "2026-05-13",
            "region": "Москва",
            "city": "Москва",
            "service_category": "body_shop",
            "operation": "paint_element",
            "canonical_part": "front_bumper",
            "currency": "RUB",
            "price": None,
            "price_min": 10000,
            "price_max": 14000,
            "price_type": RANGE_PRICE,
            "labor_rate_per_hour": None,
            "includes_materials": False,
            "materials_included": False,
            "materials_cost": None,
            "condition": "UNKNOWN",
            "quality_tier": "standard",
            "freshness": "demo_only",
            "legal_status": "synthetic_fixture",
            "verification_method": "synthetic",
            "verification_status": "synthetic",
            "availability": "unknown",
            "notes": ["Synthetic fixture for tests; not a real quote."],
        },
        {
            "record_id": "syn-labor-spb-001",
            "kind": "labor",
            "synthetic": True,
            "source": "synthetic_reference",
            "source_name": "Synthetic fixture",
            "source_url": None,
            "observed_at": "2026-05-13",
            "region": "Санкт-Петербург",
            "city": "Санкт-Петербург",
            "service_category": "body_shop",
            "operation": "replace_part",
            "canonical_part": "front_bumper",
            "currency": "RUB",
            "price": 10700,
            "price_min": 10700,
            "price_max": 10700,
            "price_type": FIXED_PRICE,
            "includes_materials": False,
            "materials_included": False,
            "condition": "UNKNOWN",
            "quality_tier": "standard",
            "freshness": "demo_only",
            "legal_status": "synthetic_fixture",
            "verification_method": "synthetic",
            "verification_status": "synthetic",
            "availability": "unknown",
            "notes": ["Synthetic fixture for tests; not a real quote."],
        },
        {
            "record_id": "syn-material-001",
            "kind": "material",
            "synthetic": True,
            "source": "synthetic_reference",
            "source_name": "Synthetic fixture",
            "source_url": None,
            "observed_at": "2026-05-13",
            "region": "Калуга",
            "city": "Калуга",
            "service_category": "body_shop",
            "operation": "materials",
            "canonical_part": "fender",
            "currency": "RUB",
            "price": None,
            "price_min": 1000,
            "price_max": 2500,
            "price_type": RANGE_PRICE,
            "includes_materials": True,
            "materials_included": True,
            "condition": "UNKNOWN",
            "quality_tier": "standard",
            "freshness": "demo_only",
            "legal_status": "synthetic_fixture",
            "verification_method": "synthetic",
            "verification_status": "synthetic",
            "availability": "unknown",
            "notes": ["Synthetic fixture for tests; not a real quote."],
        },
        {
            "record_id": "syn-part-oem-001",
            "kind": "part",
            "synthetic": True,
            "source": "synthetic_reference",
            "source_name": "Synthetic fixture",
            "source_url": None,
            "observed_at": "2026-05-13",
            "region": "Москва",
            "city": "Москва",
            "canonical_part": "front_bumper",
            "vehicle_compatibility": {"make": "Toyota", "model": "Camry", "generation": "XV70", "year_from": 2017, "year_to": 2021},
            "side": "unspecified",
            "oem_number": "521190X946",
            "manufacturer": "Toyota",
            "article": "521190X946",
            "condition": "OEM_NEW",
            "currency": "RUB",
            "price": None,
            "price_min": 25000,
            "price_max": 42000,
            "price_type": RANGE_PRICE,
            "quality_tier": "OEM",
            "freshness": "demo_only",
            "legal_status": "synthetic_fixture",
            "verification_method": "synthetic",
            "verification_status": "synthetic",
            "availability": "unknown",
            "notes": ["Synthetic fixture; OEM/article used for format testing only, not a live offer."],
        },
        {
            "record_id": "syn-part-after-001",
            "kind": "part",
            "synthetic": True,
            "source": "synthetic_reference",
            "source_name": "Synthetic fixture",
            "source_url": None,
            "observed_at": "2026-05-13",
            "region": "Москва",
            "city": "Москва",
            "canonical_part": "front_bumper",
            "vehicle_compatibility": {"make": "Toyota", "model": "Camry", "generation": "XV70", "year_from": 2017, "year_to": 2021},
            "side": "unspecified",
            "oem_number": None,
            "manufacturer": "Aftermarket",
            "article": "STTYL6000D0",
            "condition": "AFTERMARKET_NEW",
            "currency": "RUB",
            "price": None,
            "price_min": 9000,
            "price_max": 18000,
            "price_type": RANGE_PRICE,
            "quality_tier": "aftermarket",
            "freshness": "demo_only",
            "legal_status": "synthetic_fixture",
            "verification_method": "synthetic",
            "verification_status": "synthetic",
            "availability": "unknown",
            "notes": ["Synthetic fixture; not a live offer."],
        },
        {
            "record_id": "syn-part-used-001",
            "kind": "part",
            "synthetic": True,
            "source": "synthetic_reference",
            "source_name": "Synthetic fixture",
            "source_url": None,
            "observed_at": "2026-05-13",
            "region": "Новосибирск",
            "city": "Новосибирск",
            "canonical_part": "front_bumper",
            "vehicle_compatibility": {"make": "Toyota", "model": "Camry", "generation": "XV70", "year_from": 2017, "year_to": 2021},
            "side": "unspecified",
            "oem_number": None,
            "manufacturer": "Toyota",
            "article": None,
            "condition": "USED_OEM",
            "currency": "RUB",
            "price": None,
            "price_min": 12000,
            "price_max": 25000,
            "price_type": RANGE_PRICE,
            "quality_tier": "used",
            "freshness": "demo_only",
            "legal_status": "synthetic_fixture",
            "verification_method": "synthetic",
            "verification_status": "synthetic",
            "availability": "unknown",
            "notes": ["Synthetic fixture; used part can be cheaper or more expensive depending on condition."],
        },
    ]


def _load_local_json_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(data, dict) and isinstance(data.get("records"), list):
        data = data["records"]
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for row in data:
        if isinstance(row, dict):
            out.append(row)
    return out


def real_reference_observations() -> list[dict[str, Any]]:
    """Load real reference observations from local gitignored file only.

    Forward-fix P1.2.1: restricted/rights-unconfirmed observations are not stored
    in tracked source. If local file is absent, returns empty list.
    """
    return _load_local_json_records(LOCAL_REFERENCE_OBSERVATIONS_PATH)


def verified_reference_records() -> list[dict[str, Any]]:
    """Backward-compatible name. Returns local reference observations if present."""
    return real_reference_observations()


def default_reference_records(include_synthetic: bool = False) -> list[dict[str, Any]]:
    records = verified_reference_records()
    if include_synthetic:
        records = records + synthetic_reference_records()
    return records
