"""Pricing-prep contract builder (P1.0).

Prepares structured input for a future pricing engine. It does NOT calculate
or invent repair costs, prices, norm-hours or materials. Assumed repair
operations are coarse and explicitly marked non-final/requires inspection.
"""

from __future__ import annotations

from typing import Any

from hybrid_contract import CONTRACT_VERSION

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


def build_pricing_prep(final_assessment: dict[str, Any]) -> dict[str, Any]:
    """Derive the prep contract from the *final* assessment (never from prices)."""
    photos = final_assessment.get("photos") or []
    damages = _iter_final_damages(photos)
    confirmed: list[dict[str, Any]] = []
    body_parts: list[str] = []
    operations: list[dict[str, Any]] = []
    reasons: list[str] = ["damage_assessment_from_photos_only", "hidden_damage_cannot_be_excluded_from_photo"]

    for item in damages:
        part = item.get("vehicle_part") or "unknown"
        dtype = item.get("damage_type") or "unknown"
        status = item.get("confidence_status")
        user_status = item.get("user_status")
        if part != "unknown" and part not in body_parts:
            body_parts.append(part)
        confirmed.append(
            {
                "damage_id": item.get("damage_id"),
                "vehicle_part": part,
                "damage_type": dtype,
                "side": item.get("side") or "unspecified",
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

    if not damages:
        reasons.append("no_confirmed_damage_units")
    else:
        reasons.append("repair_operations_require_physical_inspection")

    return {
        "contract_version": CONTRACT_VERSION,
        "vehicle": final_assessment.get("vehicle"),
        "confirmed_damages": confirmed,
        "body_parts": body_parts,
        "assumed_repair_operations": operations,
        "needs_additional_diagnostics": True,
        "diagnostics_reasons": list(dict.fromkeys(reasons)),
        "repair_cost": None,
        "note": "pricing_engine_not_implemented_no_prices_or_norm_hours",
    }


__all__ = ["build_pricing_prep"]
