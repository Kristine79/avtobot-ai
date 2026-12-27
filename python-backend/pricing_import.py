"""Safe manual import for small pricing reference datasets (P1.1.1).

Supports CSV/JSON lists. No scraping, no network. Dry-run available.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = {
    "source_name",
    "source_url",
    "observed_at",
    "region",
    "operation",
    "currency",
    "price_type",
    "legal_status",
    "verification_method",
}

ALLOWED_PRICE_TYPES = {"FROM_PRICE", "FIXED_PRICE", "RANGE_PRICE", "HOURLY_FROM_PRICE"}
ALLOWED_CURRENCIES = {"RUB"}


class PricingImportError(ValueError):
    pass


def _is_blank(v: Any) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def _to_number(v: Any) -> float | None:
    if _is_blank(v):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(" ", "").replace(",", ".")
    try:
        return float(s)
    except ValueError as exc:
        raise PricingImportError(f"invalid_number:{v}") from exc


def _normalize_record(raw: dict[str, Any], idx: int) -> dict[str, Any]:
    rec = dict(raw)
    rec.setdefault("record_id", f"import-{idx}")
    rec.setdefault("kind", "labor")
    rec.setdefault("synthetic", False)
    # required
    missing = [k for k in REQUIRED_FIELDS if _is_blank(rec.get(k))]
    if missing:
        raise PricingImportError(f"missing_required_fields:{','.join(sorted(missing))}")
    if str(rec.get("currency")).upper() not in ALLOWED_CURRENCIES:
        raise PricingImportError("unsupported_currency")
    ptype = str(rec.get("price_type")).upper()
    if ptype not in ALLOWED_PRICE_TYPES:
        raise PricingImportError(f"invalid_price_type:{ptype}")
    rec["price_type"] = ptype
    rec["currency"] = str(rec["currency"]).upper()
    # price semantics
    pmin = _to_number(rec.get("price_min"))
    pmax = _to_number(rec.get("price_max"))
    price = _to_number(rec.get("price"))
    if ptype == "FIXED_PRICE":
        if price is None and pmin is not None and pmax == pmin:
            price = pmin
        if price is None:
            raise PricingImportError("fixed_price_requires_price")
        pmin = price if pmin is None else pmin
        pmax = price if pmax is None else pmax
    elif ptype == "FROM_PRICE":
        if pmin is None and price is not None:
            pmin = price
            price = None
        if pmin is None:
            raise PricingImportError("from_price_requires_price_min")
        if pmax is not None:
            raise PricingImportError("from_price_must_not_define_price_max")
    elif ptype == "HOURLY_FROM_PRICE":
        if pmin is None and price is not None:
            pmin = price
            price = None
        if pmin is None:
            raise PricingImportError("hourly_from_price_requires_price_min")
    elif ptype == "RANGE_PRICE":
        if pmin is None or pmax is None:
            raise PricingImportError("range_price_requires_min_and_max")
        if pmin > pmax:
            raise PricingImportError("range_price_min_gt_max")
    # no fake zeros
    for k, v in ("price", price), ("price_min", pmin), ("price_max", pmax):
        if v is not None and v <= 0:
            raise PricingImportError(f"non_positive_{k}")
    rec["price"] = price
    rec["price_min"] = pmin
    rec["price_max"] = pmax
    # provenance preserved as-is
    rec["provenance"] = {
        "source_name": rec.get("source_name"),
        "source_url": rec.get("source_url"),
        "observed_at": rec.get("observed_at"),
        "published_at": rec.get("published_at"),
        "last_updated_at": rec.get("last_updated_at"),
        "verification_method": rec.get("verification_method"),
        "verification_status": rec.get("verification_status"),
        "legal_status": rec.get("legal_status"),
    }
    return rec


def _dedupe_key(rec: dict[str, Any]) -> tuple[Any, ...]:
    return (
        rec.get("source_url"),
        rec.get("observed_at"),
        rec.get("region"),
        rec.get("operation"),
        rec.get("canonical_part"),
        rec.get("price_type"),
        rec.get("price"),
        rec.get("price_min"),
        rec.get("price_max"),
        rec.get("currency"),
    )


def load_records(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "records" in data:
            data = data["records"]
        if not isinstance(data, list):
            raise PricingImportError("json_must_be_list_or_records_object")
        return data
    if p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    raise PricingImportError("unsupported_format")


def import_price_records(path: str | Path, *, dry_run: bool = True, existing: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    raw = load_records(path)
    existing = list(existing or [])
    existing_keys = {_dedupe_key(r) for r in existing}
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    for i, row in enumerate(raw):
        try:
            rec = _normalize_record(row, i)
        except Exception as exc:
            rejected.append({"index": i, "error": str(exc), "row": row})
            continue
        key = _dedupe_key(rec)
        if key in existing_keys:
            duplicates.append({"index": i, "record_id": rec.get("record_id"), "reason": "duplicate"})
            continue
        existing_keys.add(key)
        accepted.append(rec)
    result = {
        "status": "dry_run" if dry_run else "imported",
        "total": len(raw),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "duplicate_count": len(duplicates),
        "accepted": accepted,
        "rejected": rejected,
        "duplicates": duplicates,
    }
    return result
