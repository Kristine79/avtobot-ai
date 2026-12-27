"""Provider interfaces and local reference/offline implementations (P1.1).

No paid APIs. No live network calls. Unconfigured providers return
not_configured / unavailable statuses explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from pricing_catalog import evaluate_applicability, normalize_article, normalize_part
from pricing_foundation import SCENARIOS, freshness_from_observed


@dataclass
class PriceQuote:
    source: str
    source_url: str | None
    observed_at: str | None
    region: str | None
    currency: str = "RUB"
    price: float | None = None
    price_min: float | None = None
    price_max: float | None = None
    condition: str = "UNKNOWN"
    quality_tier: str = "unknown"
    freshness: str = "unavailable"
    legal_status: str = "reference_only"
    applicability: dict[str, Any] = field(default_factory=dict)
    availability: str = "unknown"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "source_url": self.source_url,
            "observed_at": self.observed_at,
            "region": self.region,
            "currency": self.currency,
            "price": self.price,
            "price_min": self.price_min,
            "price_max": self.price_max,
            "condition": self.condition,
            "quality_tier": self.quality_tier,
            "freshness": self.freshness,
            "legal_status": self.legal_status,
            "applicability": self.applicability,
            "availability": self.availability,
            "notes": list(self.notes),
        }


class PartPriceProvider(Protocol):
    name: str
    def get_part_prices(self, query: dict[str, Any]) -> dict[str, Any]: ...


class LaborPriceProvider(Protocol):
    name: str
    def get_labor_rates(self, query: dict[str, Any]) -> dict[str, Any]: ...


class MaterialPriceProvider(Protocol):
    name: str
    def get_material_prices(self, query: dict[str, Any]) -> dict[str, Any]: ...


class MarketValueProvider(Protocol):
    name: str
    def get_market_value(self, query: dict[str, Any]) -> dict[str, Any]: ...


class NotConfiguredProvider:
    def __init__(self, name: str, kind: str, reason: str = "not_configured"):
        self.name = name
        self.kind = kind
        self.reason = reason

    def _resp(self, query: dict[str, Any]) -> dict[str, Any]:
        return {
            "provider": self.name,
            "kind": self.kind,
            "status": "not_configured",
            "reason": self.reason,
            "query": query,
            "items": [],
            "freshness": "unavailable",
        }

    def get_part_prices(self, query: dict[str, Any]) -> dict[str, Any]:
        return self._resp(query)

    def get_labor_rates(self, query: dict[str, Any]) -> dict[str, Any]:
        return self._resp(query)

    def get_material_prices(self, query: dict[str, Any]) -> dict[str, Any]:
        return self._resp(query)

    def get_market_value(self, query: dict[str, Any]) -> dict[str, Any]:
        return self._resp(query)


def _normalize_query(query: dict[str, Any]) -> dict[str, Any]:
    q = dict(query or {})
    if "canonical_part" in q or "raw_part_name" in q:
        q["canonical_part"] = normalize_part(q.get("canonical_part") or q.get("raw_part_name"))
    if "article" in q:
        q["article"] = normalize_article(q.get("article"))
    if "oem_number" in q:
        q["oem_number"] = normalize_article(q.get("oem_number"))
    return q


def _matches(query: dict[str, Any], item: dict[str, Any]) -> bool:
    q = _normalize_query(query)
    # Region filter: if query specifies region/city, require match.
    for key in ("region", "city"):
        qv = q.get(key)
        iv = item.get(key)
        if qv and iv and str(qv).strip().lower() != str(iv).strip().lower():
            return False
    if q.get("canonical_part") and item.get("canonical_part"):
        qpart = normalize_part(q.get("canonical_part"))
        ipart = normalize_part(item.get("canonical_part"))
        # allow generic unknown-part records as candidates (marked later)
        if ipart != "unknown" and qpart != ipart:
            return False
    if q.get("operation") and item.get("operation"):
        if str(q.get("operation")).strip().lower() != str(item.get("operation")).strip().lower():
            return False
    if q.get("condition") and item.get("condition"):
        if str(q.get("condition")).upper() != str(item.get("condition")).upper():
            return False
    if q.get("price_type") and item.get("price_type"):
        if str(q.get("price_type")).upper() != str(item.get("price_type")).upper():
            return False
    # Article/OEM filter only when both present.
    if q.get("article") and item.get("article"):
        if q.get("article") != normalize_article(item.get("article")):
            return False
    if q.get("oem_number") and item.get("oem_number"):
        if q.get("oem_number") != normalize_article(item.get("oem_number")):
            return False
    return True


class LocalReferenceProvider:
    """Offline/reference provider backed by a small local dataset.

    The dataset may contain verified public reference records and/or synthetic
    fixtures. Each record carries its own legal_status/freshness/provenance.
    """

    name = "local_reference"

    def __init__(self, records: list[dict[str, Any]]):
        self.records = list(records)

    def _query(self, kind: str, query: dict[str, Any]) -> dict[str, Any]:
        q = _normalize_query(query)
        items: list[dict[str, Any]] = []
        for rec in self.records:
            if rec.get("kind") != kind:
                continue
            if not _matches(q, rec):
                continue
            item = dict(rec)
            item["freshness"] = rec.get("freshness") or freshness_from_observed(rec.get("observed_at"))
            # Mark generic part candidates.
            qpart = normalize_part(q.get("canonical_part")) if q.get("canonical_part") else None
            ipart = normalize_part(item.get("canonical_part")) if item.get("canonical_part") else None
            if qpart and ipart == "unknown" and qpart != "unknown":
                item.setdefault("match_notes", []).append("generic_part_record_requires_manual_applicability_check")
            # Applicability for part records.
            if kind == "part":
                compat = rec.get("vehicle_compatibility") or {}
                pseudo = type("R", (), {"vehicle_compatibility": compat, "side": rec.get("side", "unspecified"), "oem_number": rec.get("oem_number"), "article": rec.get("article")})()
                item["applicability"] = evaluate_applicability(pseudo, q.get("vehicle") or q)
            else:
                item.setdefault("applicability", {"status": "unknown", "evidence": [], "mismatches": [], "requires_manual_confirmation": True})
            items.append(item)

        status = "ok" if items else "unavailable"
        freshness = "unavailable"
        if items:
            # Most conservative freshness.
            if any(i.get("freshness") == "fresh" for i in items):
                freshness = "fresh" if all(i.get("freshness") == "fresh" for i in items) else "stale"
            elif any(i.get("freshness") == "reference_only" for i in items):
                freshness = "reference_only"
            elif any(i.get("freshness") == "stale" for i in items):
                freshness = "stale"
            elif any(i.get("freshness") == "demo_only" for i in items):
                freshness = "demo_only"
        return {
            "provider": self.name,
            "kind": kind,
            "status": status,
            "reason": None if items else "no_matching_reference_data",
            "query": q,
            "items": items,
            "freshness": freshness,
        }

    def get_part_prices(self, query: dict[str, Any]) -> dict[str, Any]:
        return self._query("part", query)

    def get_labor_rates(self, query: dict[str, Any]) -> dict[str, Any]:
        return self._query("labor", query)

    def get_material_prices(self, query: dict[str, Any]) -> dict[str, Any]:
        return self._query("material", query)

    def get_market_value(self, query: dict[str, Any]) -> dict[str, Any]:
        return self._query("market_value", query)


def build_default_provider_registry(reference_records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    refs = reference_records or []
    local = LocalReferenceProvider(refs)
    return {
        "parts": {
            "local_reference": local,
            "rossko": NotConfiguredProvider("rossko", "part", "official_api_requires_access"),
            "zzap": NotConfiguredProvider("zzap", "part", "official_api_requires_key"),
            "autopiter": NotConfiguredProvider("autopiter", "part", "web_service_access_not_confirmed"),
        },
        "labor": {
            "local_reference": local,
            "rsa_reference": NotConfiguredProvider("rsa_reference", "labor", "no_public_programmatic_api_confirmed"),
        },
        "materials": {
            "local_reference": local,
        },
        "market": {
            "autoru": NotConfiguredProvider("autoru", "market_value", "official_api_requires_partner_access"),
            "drom": NotConfiguredProvider("drom", "market_value", "automation_access_not_confirmed"),
        },
    }


def provider_lookup(registry: dict[str, Any], kind: str, provider_name: str) -> Any:
    bucket = registry.get(kind) or {}
    provider = bucket.get(provider_name)
    if provider is None:
        return NotConfiguredProvider(provider_name, kind, "provider_unknown")
    return provider
