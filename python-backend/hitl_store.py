"""Human-in-the-loop review store (P1.0).

Stores three things separately per assessment:
1. the immutable AI result snapshot (never overwritten);
2. an append-only list of user corrections (audit trail);
3. the derived final assessment (recomputed by replaying corrections).

User corrections are NOT expert ground truth and are NEVER used to train or
auto-tune models. The store is a local JSON directory, audit-friendly and
human-readable, protected by a per-assessment ownership token (only its
SHA256 hash is stored).
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import re
import secrets
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hybrid_config import hitl_store_dir
from pricing_catalog import CANONICAL_PARTS, normalize_part
from pricing_operations import OPERATION_CATALOG
from pricing_prep import build_pricing_prep
from repair_cost_engine import SCENARIO_NAMES, applicable_scenarios_for_damage

_LOCK = threading.Lock()

_ALLOWED_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ALLOWED_TOKEN_WORD = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_ALLOWED_SIDE = {"left", "right", "unspecified"}
_ALLOWED_LINK_DECISION = {"merge", "split"}

ACTIONS = {
    "confirm",
    "reject",
    "change_type",
    "change_part",
    "change_side",
    "add_damage",
    "request_new_photo",
    "resolve_cross_photo_link",
}

_BUCKETS = ("primary_findings", "additional_candidates", "conflicts", "rejected_candidates")


class HitlStoreError(RuntimeError):
    pass


class AssessmentNotFound(HitlStoreError):
    pass


class UnauthorizedAccess(HitlStoreError):
    pass


class InvalidAction(HitlStoreError):
    pass


def new_assessment_id() -> str:
    return uuid.uuid4().hex


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _clean_text(value: Any, *, max_len: int = 500) -> str | None:
    if value is None:
        return None
    text = str(value)
    # drop control characters except regular spaces; collapse whitespace
    text = "".join(ch for ch in text if ch == " " or ch >= " ")
    text = " ".join(text.split()).strip()
    if not text:
        return None
    return text[:max_len]


def _safe_path(store_dir: Path, assessment_id: str) -> Path:
    if not _ALLOWED_ID.match(assessment_id or ""):
        raise InvalidAction("invalid_assessment_id")
    path = (store_dir / f"{assessment_id}.json").resolve()
    try:
        path.relative_to(store_dir.resolve())
    except ValueError as exc:
        raise InvalidAction("invalid_assessment_id") from exc
    return path


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def create_entry(
    ai_result: dict[str, Any],
    *,
    assessment_id: str | None = None,
    store_dir: Path | None = None,
) -> tuple[str, str]:
    """Persist the immutable AI snapshot.

    Returns ``(assessment_id, owner_token)``. Only a SHA256 hash of the token
    is stored on disk.
    """
    store_dir = store_dir or hitl_store_dir()
    assessment_id = assessment_id or new_assessment_id()
    if not _ALLOWED_ID.match(assessment_id):
        raise InvalidAction("invalid_assessment_id")
    owner_token = secrets.token_urlsafe(24)
    entry = {
        "assessment_id": assessment_id,
        "created_unix": time.time(),
        "owner_token_hash": _hash_token(owner_token),
        "ai_result": copy.deepcopy(ai_result),
        "corrections": [],
        "manual_prices": [],
        "scenario_selections": {},
        "revision": 0,
        "final": None,
        "meta": {
            "user_corrections_are_ground_truth": False,
            "used_for_model_training": False,
            "note": "AI evidence is immutable; corrections are appended and replayed.",
        },
    }
    with _LOCK:
        entry["final"] = compute_final(entry)
        _write_json(_safe_path(store_dir, assessment_id), entry)
    return assessment_id, owner_token


def _load_raw(assessment_id: str, store_dir: Path) -> dict[str, Any]:
    path = _safe_path(store_dir, assessment_id)
    if not path.is_file():
        raise AssessmentNotFound(assessment_id)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HitlStoreError("corrupted_store_entry") from exc


def load_entry(
    assessment_id: str,
    owner_token: str | None,
    *,
    store_dir: Path | None = None,
) -> dict[str, Any]:
    """Load an entry after verifying ownership (constant-time comparison)."""
    store_dir = store_dir or hitl_store_dir()
    entry = _load_raw(assessment_id, store_dir)
    expected = entry.get("owner_token_hash") or ""
    provided = _hash_token(owner_token or "")
    if not expected or not hmac.compare_digest(expected, provided):
        raise UnauthorizedAccess("invalid_owner_token")
    return entry


def _validate_new_word(field: str, value: Any) -> str:
    word = _clean_text(value, max_len=40) or ""
    word = word.lower().replace(" ", "_")
    if not _ALLOWED_TOKEN_WORD.match(word):
        raise InvalidAction(f"invalid_value_for_{field}")
    return word


def _validate_action(action: dict[str, Any]) -> dict[str, Any]:
    name = action.get("action")
    if name not in ACTIONS:
        raise InvalidAction(f"unknown_action:{name}")
    photo_id = _clean_text(action.get("photo_id"), max_len=64)
    if not photo_id:
        raise InvalidAction("photo_id_required")
    damage_id = _clean_text(action.get("damage_id"), max_len=320)
    link_id = _clean_text(action.get("link_id"), max_len=320)
    comment = _clean_text(action.get("comment"), max_len=500)
    new_value = _clean_text(action.get("new_value"), max_len=60)

    requires_damage = {"confirm", "reject", "change_type", "change_part", "change_side"}
    if name in requires_damage and not damage_id:
        raise InvalidAction("damage_id_required")
    if name in {"change_type", "change_part"}:
        new_value = _validate_new_word(name, new_value)
    elif name == "change_side":
        new_value = (new_value or "").lower()
        if new_value not in _ALLOWED_SIDE:
            raise InvalidAction("invalid_value_for_change_side")
    elif name == "resolve_cross_photo_link":
        if not link_id:
            raise InvalidAction("link_id_required")
        new_value = (new_value or "").lower()
        if new_value not in _ALLOWED_LINK_DECISION:
            raise InvalidAction("invalid_value_for_resolve_cross_photo_link")
    elif name == "add_damage":
        payload = action.get("new_damage")
        if not isinstance(payload, dict):
            raise InvalidAction("new_damage_required")
        type_value = _validate_new_word("damage_type", payload.get("damage_type"))
        part_value = _validate_new_word("vehicle_part", payload.get("vehicle_part"))
        side_value = str(payload.get("side") or "unspecified").lower()
        if side_value not in _ALLOWED_SIDE:
            raise InvalidAction("invalid_value_for_side")
        payload = {
            "damage_type": type_value,
            "vehicle_part": part_value,
            "side": side_value,
        }
        return {
            "action": name,
            "photo_id": photo_id,
            "damage_id": None,
            "link_id": None,
            "new_value": None,
            "comment": comment,
            "new_damage": payload,
        }

    return {
        "action": name,
        "photo_id": photo_id,
        "damage_id": damage_id,
        "link_id": link_id,
        "new_value": new_value,
        "comment": comment,
        "new_damage": None,
    }


def _validate_targets(entry: dict[str, Any], clean: dict[str, Any]) -> None:
    """Reject actions that point at a non-existent photo/damage/link."""
    final = entry.get("final") or entry.get("ai_result") or {}
    photos = final.get("photos") or []
    if not any(p.get("photo_id") == clean["photo_id"] for p in photos):
        raise InvalidAction("photo_not_found")
    action = clean["action"]
    if action in {"confirm", "reject", "change_type", "change_part", "change_side"}:
        if _find_claim(photos, clean["photo_id"], clean["damage_id"] or "") is None:
            raise InvalidAction("damage_not_found")
    elif action == "resolve_cross_photo_link":
        links = final.get("cross_photo_links") or []
        if not any(l.get("link_id") == clean["link_id"] for l in links):
            raise InvalidAction("link_not_found")


def _parse_manual_money(value: Any) -> float:
    if value is None or isinstance(value, bool):
        raise InvalidAction("invalid_manual_price_value")
    text = str(value).replace(",", ".").strip()
    if not text:
        raise InvalidAction("invalid_manual_price_value")
    try:
        amount = float(text)
    except (TypeError, ValueError) as exc:
        raise InvalidAction("invalid_manual_price_value") from exc
    if not math.isfinite(amount) or amount <= 0 or amount > 100000000:
        raise InvalidAction("invalid_manual_price_value")
    return round(amount, 2)


def _validate_manual_price(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise InvalidAction("invalid_manual_price")
    def txt(name, max_len=120):
        v = _clean_text(payload.get(name), max_len=max_len)
        return v

    raw_price = payload.get("price") if payload.get("price") is not None else payload.get("amount")
    price = _parse_manual_money(raw_price)
    currency = (txt("currency", 8) or "RUB").upper()
    if currency != "RUB":
        raise InvalidAction("invalid_manual_price_currency")
    ptype = (txt("price_type", 32) or "FIXED_PRICE").upper()
    if ptype not in {"FIXED_PRICE", "RANGE_PRICE", "FROM_PRICE"}:
        raise InvalidAction("invalid_manual_price_type")

    if ptype == "RANGE_PRICE":
        if payload.get("price_max") in (None, ""):
            raise InvalidAction("invalid_manual_price_value")
        price_max = _parse_manual_money(payload.get("price_max"))
        if price_max < price:
            raise InvalidAction("invalid_manual_price_value")
    elif ptype == "FIXED_PRICE":
        price_max = price
    else:  # FROM_PRICE: lower bound only, no invented upper bound
        price_max = None

    raw_manual_price_id = payload.get("manual_price_id")
    if raw_manual_price_id in (None, ""):
        manual_price_id = uuid.uuid4().hex[:12]
    else:
        if not isinstance(raw_manual_price_id, str):
            raise InvalidAction("invalid_manual_price_id")
        candidate = raw_manual_price_id.strip()
        if not _ALLOWED_ID.fullmatch(candidate):
            raise InvalidAction("invalid_manual_price_id")
        manual_price_id = candidate

    operation = txt("operation", 80)
    if operation and operation not in OPERATION_CATALOG:
        raise InvalidAction("invalid_manual_price_operation")

    raw_category = txt("category", 40)
    if raw_category:
        category = raw_category
    elif operation in {"materials", "consumables"}:
        category = "material"
    elif operation == "replace_part":
        category = "part"
    elif operation:
        category = "labor"
    else:
        category = "part"
    if category not in {"part", "labor", "material"}:
        raise InvalidAction("invalid_manual_price_category")

    canonical_part = txt("canonical_part", 80)
    if canonical_part:
        raw_part = canonical_part.strip().lower().replace("-", "_").replace(" ", "_")
        canonical_part = normalize_part(canonical_part)
        if canonical_part not in CANONICAL_PARTS or (
            canonical_part == "unknown" and raw_part != "unknown"
        ):
            raise InvalidAction("invalid_manual_price_part")

    observed_at = txt("observed_at", 32) or datetime.now(timezone.utc).date().isoformat()
    rec = {
        "manual_price_id": manual_price_id,
        "damage_id": txt("damage_id", 320),
        "operation": operation,
        "canonical_part": canonical_part,
        "category": category,
        "price": price,
        "price_min": price,
        "price_max": price_max,
        "price_type": ptype,
        "currency": currency,
        "source": txt("source", 120) or "user_provided",
        "comment": txt("comment", 300),
        "observed_at": observed_at,
        "region": txt("region", 80),
        "verified": False,
        "user_provided": True,
    }
    return rec


def _increment_revision(entry: dict[str, Any]) -> int:
    revision = int(entry.get("revision") or 0) + 1
    entry["revision"] = revision
    return revision


def _iter_active_damages(final: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for photo in final.get("photos") or []:
        for bucket in _BUCKETS:
            for item in photo.get(bucket) or []:
                if item.get("user_status") == "rejected_by_user":
                    continue
                if item.get("confidence_status") == "rejected":
                    continue
                out.append(item)
    return out


def _validate_scenario_selection(entry: dict[str, Any], payload: Any) -> tuple[str, str | None]:
    if not isinstance(payload, dict):
        raise InvalidAction("invalid_scenario_selection")
    damage_id = _clean_text(payload.get("damage_id"), max_len=320)
    if not damage_id:
        raise InvalidAction("damage_id_required")
    raw_scenario = payload.get("scenario")
    if raw_scenario in (None, ""):
        return damage_id, None
    if not isinstance(raw_scenario, str):
        raise InvalidAction("invalid_scenario")
    scenario = raw_scenario.strip().lower()
    if scenario not in SCENARIO_NAMES:
        raise InvalidAction("invalid_scenario")
    final = entry.get("final") or {}
    damage = next(
        (item for item in _iter_active_damages(final) if item.get("damage_id") == damage_id),
        None,
    )
    if damage is None:
        raise InvalidAction("damage_not_found")
    if scenario not in applicable_scenarios_for_damage(damage):
        raise InvalidAction("scenario_not_applicable")
    return damage_id, scenario


def set_scenario_selection(
    assessment_id: str,
    payload: dict[str, Any],
    owner_token: str | None,
    *,
    store_dir: Path | None = None,
) -> dict[str, Any]:
    """Persist one per-detail scenario choice (ownership checked first)."""
    store_dir = store_dir or hitl_store_dir()
    with _LOCK:
        entry = load_entry(assessment_id, owner_token, store_dir=store_dir)
        damage_id, scenario = _validate_scenario_selection(entry, payload)
        selections = dict(entry.get("scenario_selections") or {})
        if scenario is None:
            selections.pop(damage_id, None)
        else:
            selections[damage_id] = scenario
        entry["scenario_selections"] = selections
        _increment_revision(entry)
        entry["final"] = compute_final(entry)
        _write_json(_safe_path(store_dir, assessment_id), entry)
        return {
            "assessment_id": assessment_id,
            "damage_id": damage_id,
            "scenario": scenario,
            "scenario_selections": selections,
            "revision": entry["revision"],
        }


def list_manual_prices(assessment_id: str, owner_token: str | None, *, store_dir: Path | None = None) -> list[dict[str, Any]]:
    entry = load_entry(assessment_id, owner_token, store_dir=store_dir)
    return list(entry.get("manual_prices") or [])


def upsert_manual_price(assessment_id: str, payload: dict[str, Any], owner_token: str | None, *, store_dir: Path | None = None) -> dict[str, Any]:
    store_dir = store_dir or hitl_store_dir()
    with _LOCK:
        # Verify ownership before validating payload details.
        entry = load_entry(assessment_id, owner_token, store_dir=store_dir)
        clean = _validate_manual_price(payload)
        items = list(entry.get("manual_prices") or [])
        new_items: list[dict[str, Any]] = []
        replaced = False
        for item in items:
            if item.get("manual_price_id") == clean["manual_price_id"]:
                if not replaced:
                    new_items.append(clean)
                    replaced = True
                continue
            new_items.append(item)
        if not replaced:
            new_items.append(clean)
        entry["manual_prices"] = new_items
        _increment_revision(entry)
        _write_json(_safe_path(store_dir, assessment_id), entry)
    return clean


def delete_manual_price(assessment_id: str, manual_price_id: str, owner_token: str | None, *, store_dir: Path | None = None) -> dict[str, Any]:
    store_dir = store_dir or hitl_store_dir()
    if not isinstance(manual_price_id, str) or not _ALLOWED_ID.fullmatch(manual_price_id.strip()):
        raise InvalidAction("invalid_manual_price_id")
    mid = manual_price_id.strip()
    with _LOCK:
        entry = load_entry(assessment_id, owner_token, store_dir=store_dir)
        items = list(entry.get("manual_prices") or [])
        new_items = [x for x in items if x.get("manual_price_id") != mid]
        if len(new_items) == len(items):
            raise InvalidAction("manual_price_not_found")
        entry["manual_prices"] = new_items
        _increment_revision(entry)
        _write_json(_safe_path(store_dir, assessment_id), entry)
    return {"deleted": mid}


def add_action(
    assessment_id: str,
    action: dict[str, Any],
    owner_token: str | None,
    *,
    store_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify ownership, append one correction and return the updated entry."""
    store_dir = store_dir or hitl_store_dir()
    clean = _validate_action(action)
    with _LOCK:
        entry = load_entry(assessment_id, owner_token, store_dir=store_dir)
        _validate_targets(entry, clean)
        record = {
            "seq": len(entry["corrections"]) + 1,
            "timestamp_unix": time.time(),
            "action": clean["action"],
            "photo_id": clean["photo_id"],
            "damage_id": clean["damage_id"],
            "link_id": clean["link_id"],
            "new_value": clean["new_value"],
            "comment": clean["comment"],
            "new_damage": clean["new_damage"],
            "is_expert_ground_truth": False,
        }
        entry["corrections"].append(record)
        _increment_revision(entry)
        entry["final"] = compute_final(entry)
        _write_json(_safe_path(store_dir, assessment_id), entry)
    return entry


def _find_claim(
    photos: list[dict[str, Any]], photo_id: str, damage_id: str
) -> dict[str, Any] | None:
    for photo in photos:
        if photo.get("photo_id") != photo_id:
            continue
        for bucket in _BUCKETS:
            for claim in photo.get(bucket) or []:
                if claim.get("damage_id") == damage_id:
                    return claim
    return None


def _refresh_flags(final: dict[str, Any]) -> None:
    photos = final.get("photos") or []
    links = final.get("cross_photo_links") or []
    any_photos_needed = False
    any_confirmation = False
    for photo in photos:
        needs_confirm = False
        for bucket in _BUCKETS:
            for claim in photo.get(bucket) or []:
                if claim.get("user_status"):
                    continue
                if bucket == "rejected_candidates":
                    continue
                if bucket == "conflicts" or claim.get("confidence_status") != "confirmed":
                    needs_confirm = True
        photo["needs_user_confirmation"] = needs_confirm
        if photo.get("needs_additional_photos"):
            any_photos_needed = True
        if needs_confirm:
            any_confirmation = True
    for link in links:
        if link.get("needs_user_decision"):
            any_confirmation = True
    final["needs_user_confirmation"] = any_confirmation
    final["needs_additional_photos"] = bool(final.get("needs_additional_photos")) or any_photos_needed


def compute_final(entry: dict[str, Any]) -> dict[str, Any]:
    """Replay corrections over a deep copy of the AI result (original kept intact)."""
    final = copy.deepcopy(entry["ai_result"])
    photos = final.get("photos") or []
    links = final.setdefault("cross_photo_links", [])
    user_events: list[dict[str, Any]] = []

    for corr in entry.get("corrections") or []:
        action = corr.get("action")
        photo_id = corr.get("photo_id")
        damage_id = corr.get("damage_id")
        if action == "request_new_photo":
            final["needs_additional_photos"] = True
            for photo in photos:
                if photo.get("photo_id") == photo_id:
                    photo["needs_additional_photos"] = True
            user_events.append(
                {"action": action, "photo_id": photo_id, "damage_id": None, "applied": True}
            )
            continue
        if action == "resolve_cross_photo_link":
            link_id = corr.get("link_id")
            applied = False
            for link in links:
                if link.get("link_id") == link_id:
                    link["user_decision"] = corr.get("new_value")
                    link["needs_user_decision"] = False
                    applied = True
                    break
            user_events.append(
                {
                    "action": action,
                    "photo_id": photo_id,
                    "link_id": link_id,
                    "new_value": corr.get("new_value"),
                    "applied": applied,
                }
            )
            continue
        if action == "add_damage":
            payload = corr.get("new_damage") or {}
            for photo in photos:
                if photo.get("photo_id") != photo_id:
                    continue
                new_id = f"user:{photo_id}:{corr.get('seq')}"
                photo.setdefault("additional_candidates", []).append(
                    {
                        "damage_id": new_id,
                        "vehicle_part": payload.get("vehicle_part") or "unknown",
                        "damage_type": payload.get("damage_type") or "unknown",
                        "side": payload.get("side") or "unspecified",
                        "severity": None,
                        "severity_unknown": True,
                        "bbox_xyxy": None,
                        "mask_present": False,
                        "confidence_status": "uncertain",
                        "reason_codes": ["user_added_not_machine_verified"],
                        "provenance": {"source": "user", "is_expert_ground_truth": False},
                        "evidence": {},
                        "needs_user_confirmation": False,
                        "needs_additional_photos": False,
                        "repair_eligibility": "requires_user_confirmation",
                        "repair_cost": None,
                        "is_calibrated_probability": False,
                        "user_status": "added_by_user",
                    }
                )
            user_events.append(
                {"action": action, "photo_id": photo_id, "damage_id": None, "applied": True}
            )
            continue
        claim = _find_claim(photos, photo_id, damage_id or "")
        if claim is None:
            # correction references a missing claim: keep it in the audit trail
            # but mark as not applied instead of failing silently
            user_events.append(
                {
                    "action": action,
                    "photo_id": photo_id,
                    "damage_id": damage_id,
                    "applied": False,
                }
            )
            continue
        if action == "confirm":
            claim["user_status"] = "confirmed_by_user"
            claim["needs_user_confirmation"] = False
        elif action == "reject":
            claim["user_status"] = "rejected_by_user"
            claim["needs_user_confirmation"] = False
        elif action in {"change_type", "change_part", "change_side"}:
            field_map = {
                "change_type": "damage_type",
                "change_part": "vehicle_part",
                "change_side": "side",
            }
            field = field_map[action]
            overrides = claim.get("user_overrides")
            if not isinstance(overrides, dict):
                overrides = {}
                claim["user_overrides"] = overrides
            overrides.setdefault(f"original_{field}", claim.get(field))
            overrides[field] = corr.get("new_value")
            # Effective value in the derived final assessment; the original
            # AI value remains in ``user_overrides`` and in ``ai_result``.
            claim[field] = corr.get("new_value")
            claim["user_status"] = "corrected_by_user"
            claim["needs_user_confirmation"] = False
        user_events.append(
            {
                "action": action,
                "photo_id": photo_id,
                "damage_id": damage_id,
                "comment": corr.get("comment"),
                "applied": True,
            }
        )

    final["user_review"] = {
        "reviewed": bool(entry.get("corrections")),
        "events": user_events,
        "corrections_count": len(entry.get("corrections") or []),
        "is_expert_ground_truth": False,
        "used_for_model_training": False,
        "note": "user confirmations are not expert ground truth and are not used for training",
    }
    _refresh_flags(final)
    final["pricing_prep"] = build_pricing_prep(
        final, scenario_selections=entry.get("scenario_selections") or {}
    )
    return final


__all__ = [
    "ACTIONS",
    "AssessmentNotFound",
    "HitlStoreError",
    "InvalidAction",
    "UnauthorizedAccess",
    "add_action",
    "compute_final",
    "create_entry",
    "load_entry",
    "new_assessment_id",
    "set_scenario_selection",
]
