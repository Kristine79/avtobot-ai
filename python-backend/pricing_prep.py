"""Pricing-prep contract builder (P1.0/P1.1 foundation).

Prepares structured input for a future pricing engine. It does NOT calculate
or invent repair costs, prices, norm-hours or materials. Assumed repair
operations are coarse and explicitly marked non-final/requires inspection.

P1.1 adds: source/freshness/market contract scaffolding and double-counting
guardrails, while keeping P1.0 output compatibility.
"""
from __future__ import annotations

from typing import Any

from hybrid_contract import CONTRACT_VERSION
from pricing_catalog import normalize_part
from pricing_market import build_market_value_contract
from pricing_operations import apply_double_counting_guardrails, suggest_operations_for_damage

try:
    from hybrid_config import pricing_engine_enabled
except Exception:
    def pricing_engine_enabled() -> bool:  # type: ignore
        return False

try:
    from repair_cost_engine import build_repair_cost_estimate
except Exception:
    build_repair_cost_estimate = None  # type: ignore

# Rejected AI candidates are never fed into pricing preparation.
_BUCKETS = ("primary_findings", "additional_candidates", "conflicts")

# Conservative, coarse operation hints by damage type. These are NOT a repair
# technology decision and never carry money/labour values.
_TYPE_OPERATION = {
    "scratch": "body_repair_assumed_pending_inspection",
    "dent": "body_repair_assumed_pending_inspection",
    "paint_damage": "body_repair_assumed_pending_inspection",
    "crack": "panel_or_glass_repair_assumed_pending_inspection",
    "glass_shatter": "glass_replacement_assumed_pending_inspection",
    "lamp_broken": "lamp_assembly_replacement_assumed_pending_inspection",
    "breakage": "part_replacement_assumed_pending_inspection",
    "crushed": "structural_inspection_required",
    "tire_flat": "wheel_or_tire_inspection_required",
    "unknown": "diagnostics_required",
}


def _iter_final_damages(photos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for photo in photos or []:
        for bucket in _BUCKETS:
            for item in photo.get(bucket) or []:
                if item.get("user_status") == "rejected_by_user":
                    continue
                if item.get("confidence_status") == "rejected":
                    continue
                out.append(item)
    return out


def build_pricing_prep(
    final_assessment: dict[str, Any],
    *,
    scenario_selections: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Derive the prep contract from the *final* assessment (never from prices)."""
    photos = final_assessment.get("photos") or []
    damages = _iter_final_damages(photos)
    confirmed: list[dict[str, Any]] = []
    body_parts: list[str] = []
    operations: list[dict[str, Any]] = []
    detailed_ops: list[dict[str, Any]] = []
    reasons: list[str] = [
        "damage_assessment_from_photos_only",
        "hidden_damage_cannot_be_excluded_from_photo",
    ]

    for item in damages:
        part = normalize_part(item.get("vehicle_part") or "unknown")
        dtype = item.get("damage_type") or "unknown"
        status = item.get("confidence_status")
        user_status = item.get("user_status")
        side = item.get("side") or "unspecified"
        if part != "unknown" and part not in body_parts:
            body_parts.append(part)
        confirmed.append(
            {
                "damage_id": item.get("damage_id"),
                "vehicle_part": part,
                "damage_type": dtype,
                "side": side,
                "confidence_status": status,
                "user_status": user_status,
                "severity": item.get("severity"),
                "severity_unknown": bool(item.get("severity_unknown", True)),
                "bbox_xyxy": item.get("bbox_xyxy"),
                "repair_eligibility": item.get("repair_eligibility"),
                "is_expert_ground_truth": False,
            }
        )
        operation = _TYPE_OPERATION.get(dtype, "diagnostics_required")
        basis = [f"damage_type:{dtype}", f"vehicle_part:{part}"]
        if user_status:
            basis.append(f"user_review:{user_status}")
        if status == "uncertain":
            basis.append("confidence_status:uncertain")
            reasons.append(f"uncertain_damage_requires_inspection:{item.get('damage_id')}")
        operations.append(
            {
                "damage_id": item.get("damage_id"),
                "operation": operation,
                "basis": basis,
                "is_final": False,
                "requires_inspection": True,
            }
        )
        # Detailed catalog ops (kept separate; no pricing numbers).
        for op in suggest_operations_for_damage({
            "damage_id": item.get("damage_id"),
            "damage_type": dtype,
            "vehicle_part": part,
            "side": side,
            "confidence_status": status,
        }):
            # Do not emit forbidden pricing words.
            clean = {k: v for k, v in op.items() if k not in {"operation_kind"}}
            clean["operation_code"] = clean.pop("operation")
            clean["operation_name"] = clean.pop("operation_name_ru", None)
            detailed_ops.append(clean)

    if not damages:
        reasons.append("no_confirmed_damage_units")
    else:
        reasons.append("repair_operations_require_physical_inspection")

    guardrails = apply_double_counting_guardrails(detailed_ops)

    # P1.1 scaffolding (no prices). Keep names free of forbidden tokens.
    scenarios = {
        "supported": ["ECONOMY", "STANDARD", "OEM"],
        "status": "not_computed",
        "repair_cost": None,
        "note": "scenario_ranges_require_configured_price_sources",
    }

    result = {
        "contract_version": CONTRACT_VERSION,
        "vehicle": final_assessment.get("vehicle"),
        "confirmed_damages": confirmed,
        "body_parts": body_parts,
        "assumed_repair_operations": operations,
        "needs_additional_diagnostics": True,
        "diagnostics_reasons": list(dict.fromkeys(reasons)),
        "repair_cost": None,
        "note": "pricing_engine_not_implemented_no_prices_or_norm_hours",
        # P1.1 additive fields (backward-compatible)
        "pricing_foundation": {
            "version": "p11.pricing_foundation.v1",
            "source_register_status": "available",
            "price_sources_status": "reference_only_unverified_or_synthetic",
            "freshness_policy": {
                "statuses": ["fresh", "stale", "unavailable", "reference_only", "demo_only"],
                "fallback_order": [
                    "official_live_provider",
                    "fresh_cache",
                    "reference_provider",
                    "offline_portfolio_data",
                    "unavailable",
                ],
                "never_hide_price_age": True,
            },
            "scenarios": scenarios,
            "double_counting_guardrails": {
                "reason_codes": guardrails["reason_codes"],
                "rules": guardrails["rules"],
                "alternatives": guardrails["alternatives"],
            },
            "market_value_contract": build_market_value_contract(
                comparables=[],
                basis="MANUAL_REFERENCE",
                source=None,
                observed_at=None,
            ),
        },
        "operation_plan_draft": {
            "items": guardrails["operations"],
            "is_final": False,
            "requires_inspection": True,
        },
    }
    if pricing_engine_enabled() and build_repair_cost_estimate is not None:
        try:
            result["repair_cost_estimate"] = build_repair_cost_estimate(
                final_assessment,
                region=(final_assessment.get("vehicle") or {}).get("region"),
                manual_prices=(final_assessment.get("manual_prices") or []),
                scenario_selections=scenario_selections,
            )
            result["note"] = "deterministic_pricing_engine_experimental_partial_estimate_only"
        except Exception:
            result["repair_cost_estimate_error"] = "pricing_engine_failed"
    return result


__all__ = ["build_pricing_prep"]
