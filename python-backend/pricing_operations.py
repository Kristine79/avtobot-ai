"""Repair operations catalog and double-counting guardrails (P1.1)."""
from __future__ import annotations

from typing import Any

# Operation codes are coarse planning categories, not final repair technology.
OPERATION_CATALOG: dict[str, dict[str, Any]] = {
    "surface_repair": {"name_ru": "Ремонт поверхности", "kind": "repair", "requires_inspection": True},
    "dent_repair": {"name_ru": "Рихтовка/ремонт вмятины", "kind": "repair", "requires_inspection": True},
    "plastic_repair": {"name_ru": "Ремонт пластика", "kind": "repair", "requires_inspection": True},
    "replace_part": {"name_ru": "Замена детали", "kind": "replace", "requires_inspection": True},
    "remove_install": {"name_ru": "Снятие/установка", "kind": "labor", "requires_inspection": True},
    "paint_element": {"name_ru": "Окраска элемента", "kind": "paint", "requires_inspection": True},
    "local_painting": {"name_ru": "Локальная окраска", "kind": "paint", "requires_inspection": True},
    "polish": {"name_ru": "Полировка", "kind": "finish", "requires_inspection": False},
    "pdr": {"name_ru": "Беспокрасочное удаление вмятин (PDR)", "kind": "repair", "requires_inspection": True},
    "structural_repair": {"name_ru": "Силовой/структурный ремонт", "kind": "repair", "requires_inspection": True},
    "diagnostic_required": {"name_ru": "Требуется диагностика", "kind": "diagnostic", "requires_inspection": True},
    "materials": {"name_ru": "Материалы", "kind": "materials", "requires_inspection": True},
    "consumables": {"name_ru": "Расходники", "kind": "materials", "requires_inspection": True},
}


def _norm_side(side: Any) -> str:
    s = str(side or "unspecified").strip().lower()
    return s if s in {"left", "right", "unspecified"} else "unspecified"


def _part_key(item: dict[str, Any]) -> tuple[str, str]:
    return (str(item.get("vehicle_part") or "unknown"), _norm_side(item.get("side")))


def suggest_operations_for_damage(item: dict[str, Any]) -> list[dict[str, Any]]:
    """Conservative operation suggestions. No final repair decision."""
    dtype = str(item.get("damage_type") or "unknown")
    part = str(item.get("vehicle_part") or "unknown")
    side = _norm_side(item.get("side"))
    conf = str(item.get("confidence_status") or "uncertain")
    base = {
        "damage_id": item.get("damage_id"),
        "vehicle_part": part,
        "side": side,
        "is_final": False,
        "requires_inspection": True,
        "evidence_basis": [f"damage_type:{dtype}", f"vehicle_part:{part}", f"confidence:{conf}"],
    }

    ops: list[str]
    if dtype in {"scratch", "paint_damage"}:
        ops = ["surface_repair", "paint_element", "materials"]
    elif dtype == "dent":
        ops = ["dent_repair", "paint_element", "materials"]  # PDR is alternative, not auto-selected
    elif dtype == "crack":
        if part in {"front_glass", "back_glass"}:
            ops = ["replace_part", "materials", "diagnostic_required"]
        else:
            ops = ["plastic_repair", "replace_part", "diagnostic_required"]
    elif dtype == "glass_shatter":
        ops = ["replace_part", "materials", "diagnostic_required"]
    elif dtype == "lamp_broken":
        ops = ["replace_part", "remove_install", "diagnostic_required"]
    elif dtype in {"breakage", "crushed"}:
        ops = ["structural_repair", "replace_part", "diagnostic_required"]
    elif dtype == "tire_flat":
        ops = ["diagnostic_required", "replace_part"]
    else:
        ops = ["diagnostic_required"]

    out = []
    for op in ops:
        meta = OPERATION_CATALOG.get(op, {"name_ru": op, "kind": "unknown", "requires_inspection": True})
        out.append({
            **base,
            "operation": op,
            "operation_name_ru": meta["name_ru"],
            "operation_kind": meta["kind"],
            "requires_inspection": bool(meta["requires_inspection"]),
            "assumed": True,
            "confirmed": False,
        })
    return out


def apply_double_counting_guardrails(operations: list[dict[str, Any]]) -> dict[str, Any]:
    """Deduplicate/count-protect operations.

    Rules (explicit, conservative):
    - multiple scratches on same part/side do not create multiple full paint_element charges
    - remove/install for same part/side counted once
    - repair and replace remain alternatives (never both confirmed/auto-applied)
    - bundled/turnkey price must not be summed with included labor/material lines
    - same part on multiple photos is not auto-counted as multiple parts
    """
    kept: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    reason_codes: list[str] = []
    alternatives: list[dict[str, Any]] = []

    # Group by part key for dedupe.
    for op in operations:
        part = str(op.get("vehicle_part") or "unknown")
        side = _norm_side(op.get("side"))
        code = str(op.get("operation_code") or op.get("operation") or "unknown")
        key = (part, side, code)

        # Full paint/local paint dedupe per part side.
        if code in {"paint_element", "local_painting"}:
            paint_key = (part, side, "paint_element_deduped")
            if paint_key in seen:
                reason_codes.append("deduped_repeated_paint_same_part_side")
                continue
            seen.add(paint_key)
            # also prevent both full and local duplicating silently
        # Remove/install once per part side.
        if code == "remove_install":
            ri_key = (part, side, "remove_install_once")
            if ri_key in seen:
                reason_codes.append("deduped_repeated_remove_install_same_part")
                continue
            seen.add(ri_key)

        # General duplicate guard.
        if key in seen:
            reason_codes.append(f"deduped_duplicate_operation:{code}")
            continue
        seen.add(key)
        kept.append(op)

    # Repair vs replace alternatives per damage.
    by_damage: dict[str, set[str]] = {}
    for op in kept:
        did = str(op.get("damage_id") or "")
        code = str(op.get("operation_code") or op.get("operation") or "")
        by_damage.setdefault(did, set()).add(code)
    for did, codes in by_damage.items():
        if "replace_part" in codes and ({"dent_repair", "surface_repair", "plastic_repair", "pdr", "structural_repair"} & codes):
            alternatives.append({
                "damage_id": did,
                "type": "repair_vs_replace",
                "reason_code": "repair_replace_are_alternatives",
                "options": ["repair", "replace"],
                "requires_inspection": True,
            })
            reason_codes.append("repair_replace_are_alternatives")

    return {
        "operations": kept,
        "alternatives": alternatives,
        "reason_codes": list(dict.fromkeys(reason_codes)),
        "rules": [
            "multiple_scratches_same_part_no_multiple_full_paint",
            "remove_install_once_per_part_side",
            "repair_replace_are_alternatives",
            "bundled_price_not_double_counted",
            "same_part_multi_photo_not_auto_duplicate_part",
        ],
    }


def guard_bundled_price(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Prevent adding included labor/material when a bundled/turnkey price is selected."""
    bundled = [i for i in items if i.get("pricing_mode") == "bundled"]
    passthrough = [i for i in items if i.get("pricing_mode") != "bundled"]
    reason_codes: list[str] = []
    if bundled:
        # Keep bundled and only non-included passthrough.
        filtered = []
        for i in passthrough:
            if i.get("included_in_bundled"):
                reason_codes.append("excluded_included_item_due_to_bundled_price")
                continue
            filtered.append(i)
        passthrough = filtered
    return {
        "items": bundled + passthrough,
        "reason_codes": list(dict.fromkeys(reason_codes)),
    }
