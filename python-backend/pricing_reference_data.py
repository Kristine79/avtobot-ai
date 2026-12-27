"""Reference/synthetic pricing data for P1.1/P1.1.1.

IMPORTANT:
- Synthetic fixtures are explicitly marked and must never be presented as real market data.
- Real reference observations below are public price-list observations captured from
  source pages (web fetch in this run) and/or external web research context provided
  by user. They are reference observations, NOT confirmed commercial offers.
- Legal reuse/publication rights may be restricted; keep local research/demo use only
  unless rights are confirmed.
"""
from __future__ import annotations

from typing import Any

# Price semantics
FROM_PRICE = "FROM_PRICE"
FIXED_PRICE = "FIXED_PRICE"
RANGE_PRICE = "RANGE_PRICE"
HOURLY_FROM_PRICE = "HOURLY_FROM_PRICE"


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


def _base_real(source_name: str, source_url: str, region: str, city: str, observed_at: str, verification_method: str, verification_status: str, legal_status: str, published_at: str | None = None, last_updated_at: str | None = None, extra_notes: list[str] | None = None) -> dict[str, Any]:
    return {
        "synthetic": False,
        "source": source_name,
        "source_name": source_name,
        "source_url": source_url,
        "observed_at": observed_at,
        "published_at": published_at,
        "last_updated_at": last_updated_at,
        "region": region,
        "city": city,
        "currency": "RUB",
        "quality_tier": "standard",
        "freshness": "reference_only",
        "legal_status": legal_status,
        "verification_method": verification_method,
        "verification_status": verification_status,
        "availability": "unknown",
        "notes": list(extra_notes or []),
    }


def real_reference_observations() -> list[dict[str, Any]]:
    """Small set of real public price-list observations.

    These are reference observations (not live offers). They must not be used as
    final repair cost and must not be published where rights are unclear.
    """
    obs: list[dict[str, Any]] = []
    common_note = "Public price-list observation; not a binding offer; verify before production use."
    local_demo_note = "Allowed for local research/demo only until reuse rights are confirmed."

    # SOURCE A — JapAuto, Moscow (URL fetched in this run; values from external web research context provided by user)
    ja = _base_real(
        source_name="JapAuto",
        source_url="https://japauto.ru/price/prejskurant-na-kuzovnoj-remont",
        region="Москва", city="Москва", observed_at="2026-05-13",
        verification_method="external_web_research_chatgpt_2026-12-27_plus_url_fetch_2026-05-13",
        verification_status="partially_verified_public_page_url_fetched_values_from_external_research",
        legal_status="public_reference_observation_rights_unconfirmed_local_demo_only",
        extra_notes=[common_note, local_demo_note, "Materials composition for listed paint prices not confirmed.", "JapAuto page states informational/pricelist nature; not a public offer."],
    )
    for rid, operation, part, pmin, ptype, scope in [
        ("real-japauto-body-hour", "body_work_hour", "unknown", 2000, HOURLY_FROM_PRICE, "Кузовной нормочас"),
        ("real-japauto-fitting-hour", "fitting_work_hour", "unknown", 2000, HOURLY_FROM_PRICE, "Арматурный нормочас"),
        ("real-japauto-dent-hour", "dent_repair_hour", "unknown", 2000, HOURLY_FROM_PRICE, "Ремонт вмятин (час)"),
        ("real-japauto-paint-bumper", "paint_element", "front_bumper", 10500, FROM_PRICE, "Покраска бампера"),
        ("real-japauto-paint-hood", "paint_element", "hood", 12000, FROM_PRICE, "Покраска капота"),
        ("real-japauto-paint-roof-sedan", "paint_element", "roof", 12000, FROM_PRICE, "Покраска крыши седана"),
        ("real-japauto-paint-roof-wagon", "paint_element", "roof", 15000, FROM_PRICE, "Покраска крыши универсала"),
        ("real-japauto-paint-sill", "paint_element", "sill", 9000, FROM_PRICE, "Покраска порога"),
        ("real-japauto-paint-door", "paint_element", "front_door", 9000, FROM_PRICE, "Покраска двери"),
        ("real-japauto-paint-fender", "paint_element", "fender", 9000, FROM_PRICE, "Покраска крыла"),
    ]:
        rec = dict(ja)
        rec.update({
            "record_id": rid, "kind": "labor", "operation": operation, "canonical_part": part,
            "price": pmin if ptype == FIXED_PRICE else None,
            "price_min": pmin, "price_max": None, "price_type": ptype,
            "materials_included": "unknown", "includes_materials": "unknown",
            "operation_scope": scope,
            "vehicle_applicability": {"notes": ["General passenger car reference; confirm by model/body type."]},
        })
        obs.append(rec)

    ja_bundle = dict(ja)
    ja_bundle.update({
        "record_id": "real-japauto-paint-one-element-bundled", "kind": "labor", "operation": "paint_element_bundled",
        "canonical_part": "unknown", "price": None, "price_min": 19000, "price_max": None,
        "price_type": FROM_PRICE, "materials_included": True, "includes_materials": True,
        "operation_scope": "Покраска одной детали с краской и расходными материалами (bundled)",
        "source_url": "https://japauto.ru/price",
        "bundled": True, "bundled_includes": ["paint_work", "paint_materials", "consumables"],
        "vehicle_applicability": {"notes": ["Bundled price; do not add materials separately."]},
        "notes": list(ja["notes"]) + ["Bundled price from separate page; do not mix with per-element paint prices without materials."],
    })
    obs.append(ja_bundle)

    # SOURCE B — 54КузовНСК, Novosibirsk (web-fetched in this run)
    nsk = _base_real(
        source_name="54КузовНСК",
        source_url="https://54kuzovnsk.ru/tseny/",
        region="Новосибирская область", city="Новосибирск", observed_at="2026-05-13",
        verification_method="web_fetch_2026-05-13",
        verification_status="verified_public_price_page_observed",
        legal_status="public_reference_observation_rights_unconfirmed_local_demo_only",
        extra_notes=[common_note, local_demo_note, "Site states informational prices, not public offer (terms).", "Price describes complex work; includes prep/primer/paint/lacquer/polish/dent-chip removal/remove-install when needed per page text. Do not double-count included work/materials."],
    )
    nsk_rows = [
        ("real-54kuzovnsk-paint-bumper-local", "local_painting", "front_bumper", 12000, None, FROM_PRICE, "Локально (переход) бампер", True),
        ("real-54kuzovnsk-paint-bumper-full", "paint_element_bundled", "front_bumper", 15000, None, FROM_PRICE, "Полная покраска бампер (комплекс)", True),
        ("real-54kuzovnsk-paint-front-fender-local", "local_painting", "fender", 12000, None, FROM_PRICE, "Локально переднее крыло", True),
        ("real-54kuzovnsk-paint-front-fender-full", "paint_element_bundled", "fender", 14000, None, FROM_PRICE, "Полная покраска переднее крыло (комплекс)", True),
        ("real-54kuzovnsk-paint-rear-fender-local", "local_painting", "quarter_panel", 12000, None, FROM_PRICE, "Локально заднее крыло", True),
        ("real-54kuzovnsk-paint-rear-fender-full", "paint_element_bundled", "quarter_panel", 14000, None, FROM_PRICE, "Полная покраска заднее крыло (комплекс)", True),
        ("real-54kuzovnsk-paint-door-local", "local_painting", "front_door", 12000, None, FROM_PRICE, "Локально дверь", True),
        ("real-54kuzovnsk-paint-door-full", "paint_element_bundled", "front_door", 15000, None, FROM_PRICE, "Полная покраска дверь (комплекс)", True),
        ("real-54kuzovnsk-paint-hood-local", "local_painting", "hood", 12000, None, FROM_PRICE, "Локально капот", True),
        ("real-54kuzovnsk-paint-hood-full", "paint_element_bundled", "hood", 15000, None, FROM_PRICE, "Полная покраска капот (комплекс)", True),
        ("real-54kuzovnsk-paint-roof-full", "paint_element_bundled", "roof", 18000, None, FROM_PRICE, "Полная покраска крыша (комплекс)", True),
        ("real-54kuzovnsk-paint-sill-local", "local_painting", "sill", 12000, None, FROM_PRICE, "Локально порог", True),
        ("real-54kuzovnsk-paint-sill-full", "paint_element_bundled", "sill", 14000, None, FROM_PRICE, "Полная покраска порог (комплекс)", True),
        ("real-54kuzovnsk-paint-trunk-local", "local_painting", "trunk_lid", 12000, None, FROM_PRICE, "Локально крышка багажника", True),
        ("real-54kuzovnsk-paint-trunk-full", "paint_element_bundled", "trunk_lid", 15000, None, FROM_PRICE, "Полная покраска крышка багажника (комплекс)", True),
    ]
    for rid, operation, part, pmin, pmax, ptype, scope, bundled in nsk_rows:
        rec = dict(nsk)
        rec.update({
            "record_id": rid, "kind": "labor", "operation": operation, "canonical_part": part,
            "price": pmin if ptype == FIXED_PRICE else None,
            "price_min": pmin, "price_max": pmax, "price_type": ptype,
            "materials_included": "unknown", "includes_materials": "unknown",
            "operation_scope": scope,
            "bundled": bundled,
            "bundled_includes": ["surface_prep", "primer", "paint", "lacquer", "polish", "dent_chip_removal_as_needed", "remove_install_as_needed"] if ("full" in rid or "bundled" in operation) else [],
            "vehicle_applicability": {"notes": ["Scope/severity limits not fully specified; confirm by inspection."]},
        })
        obs.append(rec)

    # SOURCE C — Autorama, Kaluga (web-fetched in this run)
    ar = _base_real(
        source_name="Авторама",
        source_url="https://autorama-kaluga.ru/services/auto-body-shops/",
        region="Калуга", city="Калуга", observed_at="2026-05-13",
        verification_method="web_fetch_2026-05-13",
        verification_status="verified_public_price_page_observed",
        legal_status="public_reference_observation_rights_unconfirmed_local_demo_only",
        extra_notes=[common_note, local_demo_note, "Materials inclusion not confirmed."],
    )
    ar_rows = [
        ("real-autorama-paint-new-removable-front-fender", "paint_element_new_part", "fender", 11000, 13500, RANGE_PRICE, "Покраска нового съемного переднего крыла", "unknown"),
        ("real-autorama-dent-repair", "dent_repair", "unknown", 3500, None, FROM_PRICE, "Рихтовка деформированной детали", "unknown"),
        ("real-autorama-bench-setup", "bench_setup", "body_shell", 3500, 3500, FIXED_PRICE, "Установка а/м на стапель", False),
        ("real-autorama-body-alignment", "body_alignment", "body_shell", 8000, None, FROM_PRICE, "Устранение перекоса кузова", False),
    ]
    for rid, operation, part, pmin, pmax, ptype, scope, materials in ar_rows:
        rec = dict(ar)
        rec.update({
            "record_id": rid, "kind": "labor", "operation": operation, "canonical_part": part,
            "price": pmin if ptype == FIXED_PRICE else None,
            "price_min": pmin, "price_max": pmax, "price_type": ptype,
            "materials_included": materials, "includes_materials": materials,
            "operation_scope": scope,
            "vehicle_applicability": {"notes": ["New removable fender price must not be auto-applied to repaired fender." if "new" in rid else "Confirm applicability by inspection."]},
        })
        obs.append(rec)

    # SOURCE D — Цех 40, Kaluga (web-fetched in this run)
    c40 = _base_real(
        source_name="Цех 40",
        source_url="https://tseh40.ru/malyarnye-raboty/",
        region="Калуга", city="Калуга", observed_at="2026-05-13",
        verification_method="web_fetch_2026-05-13",
        verification_status="verified_public_price_page_observed",
        legal_status="public_reference_observation_rights_unconfirmed_local_demo_only",
        extra_notes=[common_note, local_demo_note, "Site states prices are informational; actual cost requires clarification. Price list update date not confirmed."],
    )
    c40_rows = [
        ("real-ceh40-paint-standard-element", "paint_element", "unknown", 4500, None, FROM_PRICE, "Покраска стандартного элемента: бампер, дверь, крыло, крышка багажника, порог", "unknown"),
        ("real-ceh40-paint-hood-roof", "paint_element", "hood", 6000, None, FROM_PRICE, "Покраска капота/крыши", "unknown"),
        ("real-ceh40-materials-standard", "materials", "unknown", 1000, None, FROM_PRICE, "Материалы для стандартного элемента", True),
        ("real-ceh40-materials-hood-roof", "materials", "hood", 1500, None, FROM_PRICE, "Материалы для капота/крыши", True),
        ("real-ceh40-color-match", "color_matching", "unknown", 800, None, FROM_PRICE, "Подбор цвета", False),
        ("real-ceh40-repair-fender-front", "body_repair", "fender", 1000, None, FROM_PRICE, "Кузовной ремонт переднее крыло", False),
        ("real-ceh40-repair-fender-rear", "body_repair", "quarter_panel", 1000, None, FROM_PRICE, "Кузовной ремонт заднее крыло", False),
        ("real-ceh40-repair-bumper", "body_repair", "front_bumper", 1000, None, FROM_PRICE, "Кузовной ремонт бампер", False),
        ("real-ceh40-repair-door", "body_repair", "front_door", 1000, None, FROM_PRICE, "Кузовной ремонт дверь", False),
        ("real-ceh40-repair-sill", "body_repair", "sill", 1000, None, FROM_PRICE, "Кузовной ремонт порог", False),
        ("real-ceh40-repair-hood", "body_repair", "hood", 1500, None, FROM_PRICE, "Кузовной ремонт капот", False),
        ("real-ceh40-repair-roof", "body_repair", "roof", 1500, None, FROM_PRICE, "Кузовной ремонт крыша", False),
        ("real-ceh40-repair-trunk", "body_repair", "trunk_lid", 1500, None, FROM_PRICE, "Кузовной ремонт крышка багажника", False),
        ("real-ceh40-polish-element", "polish", "unknown", 500, None, FROM_PRICE, "Полировка элемента", False),
    ]
    for rid, operation, part, pmin, pmax, ptype, scope, materials in c40_rows:
        rec = dict(c40)
        kind = "material" if operation == "materials" else "labor"
        rec.update({
            "record_id": rid, "kind": kind, "operation": operation, "canonical_part": part,
            "price": pmin if ptype == FIXED_PRICE else None,
            "price_min": pmin, "price_max": pmax, "price_type": ptype,
            "materials_included": materials, "includes_materials": materials,
            "operation_scope": scope,
            "vehicle_applicability": {"notes": ["Standard element category; confirm exact part/size/complexity."]},
        })
        obs.append(rec)

    return obs


def verified_reference_records() -> list[dict[str, Any]]:
    """Real reference observations available for local reference provider.

    Name kept for backward compatibility with P1.1. These are verified as public
    price-list observations (or partially verified where noted), but remain
    reference-only and not final commercial offers.
    """
    return real_reference_observations()


def default_reference_records(include_synthetic: bool = False) -> list[dict[str, Any]]:
    records = verified_reference_records()
    if include_synthetic:
        records = records + synthetic_reference_records()
    return records
