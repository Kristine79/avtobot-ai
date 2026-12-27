"""Deterministic repair cost engine (P1.2).

No LLM pricing. No invented prices. Uses existing pricing foundation.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from pricing_catalog import normalize_part
from pricing_operations import apply_double_counting_guardrails, suggest_operations_for_damage
from pricing_providers import LocalReferenceProvider
from pricing_reference_data import default_reference_records

ENGINE_VERSION = "p12.repair_cost_engine.v1"
MONEY_Q = Decimal("0.01")


def _d(v: Any) -> Decimal | None:
    if v is None or v == "":
        return None
    if isinstance(v, Decimal):
        return v
    try:
        return Decimal(str(v))
    except Exception:
        return None


def _q(v: Decimal | None) -> str | None:
    if v is None:
        return None
    return str(v.quantize(MONEY_Q, rounding=ROUND_HALF_UP))


def _money(v: Decimal | None) -> dict[str, Any] | None:
    if v is None:
        return None
    return {"amount": _q(v), "currency": "RUB"}


def _status_from_bounds(low: Decimal | None, base: Decimal | None, high: Decimal | None, *, missing: bool, diagnostic: bool) -> str:
    if diagnostic:
        return "DIAGNOSTIC_REQUIRED"
    if missing:
        return "PARTIAL_ESTIMATE"
    if low is not None and base is not None and high is not None and low == base == high:
        return "COMPLETE_REFERENCE_ESTIMATE"
    if low is not None or base is not None or high is not None:
        return "PARTIAL_ESTIMATE"
    return "UNAVAILABLE"


def _bound_type(low: Decimal | None, base: Decimal | None, high: Decimal | None) -> str:
    if low is None and base is None and high is None:
        return "UNKNOWN"
    if low is not None and base is not None and high is not None and low == base == high:
        return "FIXED"
    if low is not None and high is not None:
        return "BOUNDED_RANGE"
    if low is not None and high is None:
        return "LOWER_BOUND_ONLY"
    return "UNKNOWN"


def _iter_final_damages(photos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for photo in photos or []:
        for bucket in ("primary_findings", "additional_candidates", "conflicts"):
            for item in photo.get(bucket) or []:
                if item.get("user_status") == "rejected_by_user":
                    continue
                if item.get("confidence_status") == "rejected":
                    continue
                out.append(item)
    return out


def _op_to_pricing_kind(op_code: str) -> str:
    if op_code in {"materials", "consumables"}:
        return "material"
    return "labor"


def _cost_kind(op_code: str) -> str:
    """Public cost bucket used by the UI breakdown (part / material / labor)."""
    if op_code == "replace_part":
        return "part"
    if op_code in {"materials", "consumables"}:
        return "material"
    return "labor"


def _price_from_record(rec: dict[str, Any], *, quantity: Decimal) -> dict[str, Any]:
    ptype = str(rec.get("price_type") or "").upper()
    price = _d(rec.get("price"))
    pmin = _d(rec.get("price_min"))
    pmax = _d(rec.get("price_max"))
    note_codes: list[str] = []
    low = base = high = None
    if ptype == "FIXED_PRICE":
        val = price if price is not None else pmin
        low = base = high = val * quantity if val is not None else None
        note_codes.append("fixed_price_observation")
    elif ptype == "RANGE_PRICE":
        low = pmin * quantity if pmin is not None else None
        high = pmax * quantity if pmax is not None else None
        base = None  # do not guess midpoint
        note_codes.append("range_price_no_midpoint_guess")
    elif ptype in {"FROM_PRICE", "HOURLY_FROM_PRICE"}:
        low = pmin * quantity if pmin is not None else (price * quantity if price is not None else None)
        base = None
        high = None
        note_codes.append("lower_bound_only_no_upper_bound")
        if ptype == "HOURLY_FROM_PRICE":
            note_codes.append("hourly_rate_requires_confirmed_hours")
    else:
        # legacy records
        if pmin is not None and pmax is not None:
            low, high, base = pmin * quantity, pmax * quantity, None
            note_codes.append("legacy_range_interpreted")
        elif pmin is not None:
            low, base, high = pmin * quantity, None, None
            note_codes.append("legacy_lower_bound_interpreted")
    return {
        "low": _money(low),
        "base": _money(base),
        "high": _money(high),
        "_raw": {"low": low, "base": base, "high": high},
        "price_type": ptype or "UNKNOWN",
        "bound_type": _bound_type(low, base, high),
        "reason_codes": note_codes,
        "source": {
            "source": rec.get("source_name") or rec.get("source"),
            "source_url": rec.get("source_url"),
            "observed_at": rec.get("observed_at"),
            "freshness": rec.get("freshness"),
            "legal_status": rec.get("legal_status"),
            "record_id": rec.get("record_id"),
            "manual_price_id": rec.get("manual_price_id"),
            "user_provided": bool(rec.get("user_provided", False)),
            "verified": rec.get("verified"),
            "comment": rec.get("comment"),
            "materials_included": rec.get("materials_included"),
            "bundled": rec.get("bundled"),
        },
    }


def _select_best(records: list[dict[str, Any]], *, region: str | None, city: str | None) -> dict[str, Any] | None:
    if not records:
        return None
    def score(r: dict[str, Any]) -> tuple[int, int, int]:
        s = 0
        if city and str(r.get("city") or "").lower() == city.lower():
            s += 100
        elif region and str(r.get("region") or "").lower() == region.lower():
            s += 50
        elif region and str(r.get("region") or "") and str(r.get("region") or "").lower() != region.lower():
            s -= 50
        # prefer non-bundled for atomic ops, but keep available
        if not r.get("bundled"):
            s += 10
        # prefer reference observations over demo_only
        if r.get("freshness") == "reference_only":
            s += 5
        # prefer records with explicit price
        if r.get("price_min") is not None or r.get("price") is not None:
            s += 1
        return (s, 0, 0)
    ranked = sorted(records, key=score, reverse=True)
    best = ranked[0]
    # if region requested but best is from different region, mark fallback
    best = dict(best)
    if region and best.get("region") and str(best.get("region")).lower() != region.lower():
        best["_region_fallback"] = True
    return best


def _base_line(op: dict[str, Any], *, part: str, code: str, damage_id: Any, qty: Decimal) -> dict[str, Any]:
    return {
        "damage_id": damage_id,
        "canonical_part": part,
        "vehicle_part": op.get("vehicle_part") or part,
        "operation": code,
        "operation_name": op.get("operation_name_ru") or code,
        "operation_kind": op.get("operation_kind"),
        "cost_kind": _cost_kind(code),
        "quantity": str(qty),
    }


def _resolve_operation_price(op: dict[str, Any], *, provider: LocalReferenceProvider, vehicle: dict[str, Any], region: str | None, manual_prices: list[dict[str, Any]]) -> dict[str, Any]:
    code = op.get("operation_code") or op.get("operation") or "unknown"
    raw_part = op.get("vehicle_part")
    part = normalize_part(raw_part)
    damage_id = op.get("damage_id")
    qty = _d(op.get("quantity") or 1) or Decimal("1")
    base_line = _base_line(op, part=part, code=code, damage_id=damage_id, qty=qty)

    # manual override first (user-provided, not independently verified)
    for mp in manual_prices or []:
        if mp.get("damage_id") and mp.get("damage_id") != damage_id:
            continue
        if mp.get("operation") and mp.get("operation") != code:
            continue
        if mp.get("canonical_part") and normalize_part(mp.get("canonical_part")) != part:
            continue
        amount = _d(mp.get("price") or mp.get("price_min") or mp.get("amount"))
        if amount is None:
            continue
        ptype = str(mp.get("price_type") or "FIXED_PRICE").upper()
        rec = {
            "source_name": mp.get("source") or "user_provided",
            "source_url": mp.get("source_url"),
            "observed_at": mp.get("observed_at"),
            "freshness": "reference_only",
            "legal_status": "user_provided_unverified",
            "record_id": mp.get("record_id") or mp.get("manual_price_id") or "manual",
            "manual_price_id": mp.get("manual_price_id") or mp.get("record_id") or "manual",
            "user_provided": True,
            "verified": False,
            "comment": mp.get("comment"),
            "materials_included": mp.get("materials_included"),
            "bundled": False,
            "price_type": ptype,
            "price": amount if ptype == "FIXED_PRICE" else None,
            "price_min": amount,
            "price_max": _d(mp.get("price_max")) if ptype == "RANGE_PRICE" else amount if ptype == "FIXED_PRICE" else None,
        }
        priced = _price_from_record(rec, quantity=qty)
        priced["reason_codes"].append("manual_user_price_unverified")
        priced["selected"] = True
        return {
            **base_line,
            "status": "PRICED_MANUAL",
            "priced": priced,
            "missing_reason": None,
        }

    kind = _op_to_pricing_kind(code)
    q = {"canonical_part": part, "operation": code, "region": region or vehicle.get("region")}
    if vehicle.get("city"):
        q["city"] = vehicle.get("city")
    resp = provider.get_labor_rates(q) if kind == "labor" else provider.get_material_prices(q)
    items = resp.get("items") or []
    # fallback: try without strict operation for generic paint/repair where catalog uses different op names
    if not items and kind == "labor":
        q2 = {"canonical_part": part, "region": region or vehicle.get("region")}
        if vehicle.get("city"):
            q2["city"] = vehicle.get("city")
        resp2 = provider.get_labor_rates(q2)
        # keep only semantically close ops
        op_family = {
            "paint_element": {"paint_element", "paint_element_bundled", "local_painting"},
            "local_painting": {"local_painting", "paint_element"},
            "surface_repair": {"body_repair", "dent_repair"},
            "dent_repair": {"dent_repair", "body_repair", "pdr"},
            "plastic_repair": {"body_repair"},
            "replace_part": {"replace_part"},
            "remove_install": {"remove_install"},
            "polish": {"polish"},
        }.get(code, {code})
        items = [i for i in (resp2.get("items") or []) if str(i.get("operation")) in op_family]

    chosen = _select_best(items, region=region or vehicle.get("region"), city=vehicle.get("city"))
    if not chosen:
        return {
            **base_line,
            "status": "MISSING_PRICE",
            "priced": None,
            "missing_reason": "no_matching_price_reference",
        }
    priced = _price_from_record(chosen, quantity=qty)
    if chosen.get("_region_fallback"):
        priced["reason_codes"].append("region_fallback_used")
        priced["warnings"] = ["price_from_different_region_reference_only"]
    if chosen.get("materials_included") == "unknown":
        priced["reason_codes"].append("materials_inclusion_unknown")
    if chosen.get("bundled"):
        priced["reason_codes"].append("bundled_price_scope_check_required")
    return {
        **base_line,
        "status": "PRICED",
        "priced": priced,
        "missing_reason": None,
    }


def _sum_lines(lines: list[dict[str, Any]]) -> dict[str, Any]:
    low = Decimal("0")
    base = Decimal("0")
    high = Decimal("0")
    has_low = has_base = has_high = False
    all_low = all_base = all_high = True
    missing = False
    for line in lines:
        priced = line.get("priced")
        if not priced:
            missing = True
            continue
        raw = priced.get("_raw") or {}
        l = raw.get("low"); b = raw.get("base"); h = raw.get("high")
        if l is not None: low += l; has_low = True
        else: missing = True; all_low = False
        if b is not None: base += b; has_base = True
        else: missing = True; all_base = False
        if h is not None: high += h; has_high = True
        else: all_high = False
    return {
        # A sum bound is only reported when every priced line has it, otherwise
        # mixing FROM/FIXED lines would produce an inverted or fake range.
        "low": low if has_low and all_low else None,
        "base": base if has_base and all_base and not missing else None,
        "high": high if has_high and all_high else None,
        "has_any_known": has_low or has_base or has_high,
        "missing": missing,
    }


def _component_summary(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """Known cost bounds for one component (labor/parts/materials).

    Missing prices are excluded from sums and counted explicitly; never 0.
    Bounds are only reported when all priced lines in the component carry them.
    """
    low = Decimal("0")
    base = Decimal("0")
    high = Decimal("0")
    has_low = has_base = has_high = False
    all_low = all_base = all_high = True
    priced_count = 0
    unpriced_count = 0
    for line in lines:
        priced = line.get("priced")
        if not priced:
            unpriced_count += 1
            continue
        priced_count += 1
        raw = priced.get("_raw") or {}
        l = raw.get("low")
        b = raw.get("base")
        h = raw.get("high")
        if l is not None:
            low += l
            has_low = True
        else:
            all_low = False
        if b is not None:
            base += b
            has_base = True
        else:
            all_base = False
        if h is not None:
            high += h
            has_high = True
        else:
            all_high = False
    return {
        "low": _money(low) if has_low and all_low else None,
        "base": _money(base) if has_base and all_base else None,
        "high": _money(high) if has_high and all_high else None,
        "priced_operations_count": priced_count,
        "unpriced_operations_count": unpriced_count,
        "has_data": has_low or has_base or has_high,
    }


def _cost_breakdown(lines: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "labor": _component_summary([l for l in lines if l.get("cost_kind") == "labor"]),
        "parts": _component_summary([l for l in lines if l.get("cost_kind") == "part"]),
        "materials": _component_summary([l for l in lines if l.get("cost_kind") == "material"]),
    }


def _collect_source_details(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for line in lines:
        source = (line.get("priced") or {}).get("source")
        if not isinstance(source, dict) or not source:
            continue
        key = (
            source.get("record_id"),
            source.get("manual_price_id"),
            source.get("source"),
            source.get("source_url"),
            source.get("observed_at"),
        )
        if key in seen:
            continue
        seen.add(key)
        details.append(dict(source))
    return details


def build_repair_cost_estimate(final_assessment: dict[str, Any], *, region: str | None = None, manual_prices: list[dict[str, Any]] | None = None, include_synthetic: bool = False) -> dict[str, Any]:
    vehicle = final_assessment.get("vehicle") or {}
    region = region or vehicle.get("region")
    if manual_prices is None:
        manual_prices = final_assessment.get("manual_prices") or []
    provider = LocalReferenceProvider(default_reference_records(include_synthetic=include_synthetic))
    damages = _iter_final_damages(final_assessment.get("photos") or [])
    confirmed_damages = [
        {
            "damage_id": item.get("damage_id"),
            "vehicle_part": normalize_part(item.get("vehicle_part") or "unknown"),
            "damage_type": item.get("damage_type") or "unknown",
            "side": item.get("side") or "unspecified",
            "confidence_status": item.get("confidence_status"),
            "user_status": item.get("user_status"),
        }
        for item in damages
    ]

    detailed_ops: list[dict[str, Any]] = []
    for item in damages:
        for op in suggest_operations_for_damage({
            "damage_id": item.get("damage_id"),
            "damage_type": item.get("damage_type") or "unknown",
            "vehicle_part": normalize_part(item.get("vehicle_part") or "unknown"),
            "side": item.get("side") or "unspecified",
            "confidence_status": item.get("confidence_status"),
        }):
            clean = dict(op)
            clean["operation_code"] = clean.pop("operation")
            detailed_ops.append(clean)

    guardrails = apply_double_counting_guardrails(detailed_ops)
    ops = guardrails["operations"]

    # Split into repair vs replace scenarios at damage level
    repair_ops = [o for o in ops if o.get("operation_code") != "replace_part"]
    replace_ops = [o for o in ops if o.get("operation_code") in {"replace_part", "remove_install", "paint_element", "local_painting", "materials", "diagnostic_required"} and (o.get("operation_code") == "replace_part" or any(a.get("damage_id")==o.get("damage_id") and a.get("type")=="repair_vs_replace" for a in guardrails["alternatives"]))]

    def scenario(name: str, scenario_ops: list[dict[str, Any]]) -> dict[str, Any]:
        lines = [_resolve_operation_price(o, provider=provider, vehicle=vehicle, region=region, manual_prices=manual_prices or []) for o in scenario_ops]
        totals = _sum_lines(lines)
        breakdown = _cost_breakdown(lines)
        source_details = _collect_source_details(lines)
        missing_items = [l for l in lines if l["status"] == "MISSING_PRICE"]
        priced_count = sum(1 for l in lines if l["status"] in {"PRICED", "PRICED_MANUAL"})
        diagnostic_count = sum(1 for l in lines if l.get("operation") == "diagnostic_required")
        status = _status_from_bounds(totals["low"], totals["base"], totals["high"], missing=totals["missing"] or bool(missing_items), diagnostic=diagnostic_count > 0 and priced_count == 0)
        manual_ids: list[str] = []
        for line in lines:
            mid = ((line.get("priced") or {}).get("source") or {}).get("manual_price_id")
            if mid and mid not in manual_ids:
                manual_ids.append(str(mid))
        # Strip internal Decimal helper before exposing the payload.
        for line in lines:
            if isinstance(line.get("priced"), dict):
                line["priced"].pop("_raw", None)
        return {
            "scenario": name,
            "estimate_status": status,
            "bound_type": _bound_type(totals["low"], totals["base"], totals["high"]),
            "known_subtotal": {"low": _money(totals["low"]), "base": _money(totals["base"]), "high": _money(totals["high"])},
            "final_total": None,
            "final_total_note": "not_computed_when_missing_or_uncertain",
            "coverage": {
                "required_operations_count": len(lines),
                "priced_operations_count": priced_count,
                "unpriced_operations_count": len(lines) - priced_count,
                "diagnostic_required_count": diagnostic_count,
            },
            "cost_breakdown": breakdown,
            "missing_items": [
                {
                    "damage_id": m["damage_id"],
                    "canonical_part": m["canonical_part"],
                    "vehicle_part": m.get("vehicle_part") or m["canonical_part"],
                    "operation": m["operation"],
                    "operation_name": m.get("operation_name") or m["operation"],
                    "cost_kind": m.get("cost_kind"),
                    "reason": m["missing_reason"],
                }
                for m in missing_items
            ],
            "lines": lines,
            "sources": sorted({s.get("source_url") for s in source_details if s.get("source_url")}),
            "source_details": source_details,
            "manual_prices_used": manual_ids,
            "assumptions": ["reference_observations_only", "no_hidden_damage_included", "diagnostics_may_change_scope"],
            "warnings": ["partial_estimate_not_final_quote"] if status != "COMPLETE_REFERENCE_ESTIMATE" else [],
        }

    # basic two alternatives; if no replace ops detected, still emit diagnostic-required placeholder
    has_replace = any(o.get("operation_code") == "replace_part" for o in ops)
    scenarios = [scenario("REPAIR", repair_ops)]
    if has_replace:
        scenarios.append(scenario("REPLACE", replace_ops))
    else:
        empty_component = {"low": None, "base": None, "high": None, "priced_operations_count": 0, "unpriced_operations_count": 0, "has_data": False}
        scenarios.append({
            "scenario": "REPLACE",
            "estimate_status": "UNAVAILABLE",
            "bound_type": "UNKNOWN",
            "known_subtotal": {"low": None, "base": None, "high": None},
            "final_total": None,
            "final_total_note": "no_replacement_scenario_resolved",
            "coverage": {"required_operations_count": 0, "priced_operations_count": 0, "unpriced_operations_count": 0, "diagnostic_required_count": 0},
            "cost_breakdown": {"labor": dict(empty_component), "parts": dict(empty_component), "materials": dict(empty_component)},
            "missing_items": [],
            "lines": [],
            "sources": [],
            "source_details": [],
            "manual_prices_used": [],
            "assumptions": [],
            "warnings": ["replacement_not_applicable_or_not_priced"],
        })

    # map to ECONOMY/STANDARD/OEM as status carriers (no fake differentiation without part prices)
    econ_std_oem = []
    for name in ("ECONOMY", "STANDARD", "OEM"):
        econ_std_oem.append({
            "scenario": name,
            "estimate_status": "UNAVAILABLE",
            "bound_type": "UNKNOWN",
            "known_subtotal": {"low": None, "base": None, "high": None},
            "final_total": None,
            "missing_items": [{"reason": "no_confirmed_part_prices_for_scenario"}],
            "coverage": {"required_operations_count": 0, "priced_operations_count": 0, "unpriced_operations_count": 0, "diagnostic_required_count": 0},
            "cost_breakdown": {"labor": None, "parts": None, "materials": None},
            "sources": [],
            "source_details": [],
            "manual_prices_used": [],
            "assumptions": ["scenario_requires_part_price_data"],
            "warnings": ["no_part_price_data_no_fake_scenario_difference"],
        })

    scenario_statuses = [s.get("estimate_status") for s in scenarios]
    if not damages:
        overall_status = "UNAVAILABLE"
    elif "DIAGNOSTIC_REQUIRED" in scenario_statuses:
        overall_status = "DIAGNOSTIC_REQUIRED"
    elif "PARTIAL_ESTIMATE" in scenario_statuses:
        overall_status = "PARTIAL_ESTIMATE"
    elif "COMPLETE_REFERENCE_ESTIMATE" in scenario_statuses:
        overall_status = "COMPLETE_REFERENCE_ESTIMATE"
    else:
        overall_status = "UNAVAILABLE"

    applied_manual_ids: list[str] = []
    for s in scenarios:
        for mid in s.get("manual_prices_used") or []:
            if mid not in applied_manual_ids:
                applied_manual_ids.append(mid)

    return {
        "engine_version": ENGINE_VERSION,
        "deterministic": True,
        "currency": "RUB",
        "region": region,
        "assessment_id": final_assessment.get("assessment_id"),
        "estimate_status": overall_status,
        "confirmed_damages": confirmed_damages,
        "repair_vs_replace": scenarios,
        "quality_scenarios": econ_std_oem,
        "double_counting_guardrails": {
            "reason_codes": guardrails["reason_codes"],
            "rules": guardrails["rules"],
            "alternatives": guardrails["alternatives"],
        },
        "manual_prices_used": applied_manual_ids,
        "limitations": [
            "reference_observations_only_not_final_quote",
            "hidden_damage_not_included",
            "no_llm_price_generation",
            "rights_unconfirmed_local_demo_only",
        ],
    }


__all__ = ["ENGINE_VERSION", "build_repair_cost_estimate"]
