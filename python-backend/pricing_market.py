"""Market value contract and comparable-vehicle model (P1.1).

No market valuation model is trained. No scraping. This only defines the
contract for future providers and safe handling rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

MarketValueBasis = Literal[
    "UNDAMAGED_COMPARABLES",
    "DAMAGED_COMPARABLES",
    "EXTERNAL_VALUATION_API",
    "MANUAL_REFERENCE",
]


@dataclass
class ComparableVehicle:
    make: str | None = None
    model: str | None = None
    generation: str | None = None
    restyle: str | None = None
    year: int | None = None
    mileage: int | None = None
    engine: str | None = None
    transmission: str | None = None
    drive: str | None = None
    trim: str | None = None
    region: str | None = None
    asking_price: float | None = None
    seller_type: str | None = None
    source: str | None = None
    observed_at: str | None = None
    damaged: bool | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "make": self.make,
            "model": self.model,
            "generation": self.generation,
            "restyle": self.restyle,
            "year": self.year,
            "mileage": self.mileage,
            "engine": self.engine,
            "transmission": self.transmission,
            "drive": self.drive,
            "trim": self.trim,
            "region": self.region,
            "asking_price": self.asking_price,
            "seller_type": self.seller_type,
            "source": self.source,
            "observed_at": self.observed_at,
            "damaged": self.damaged,
            "notes": list(self.notes),
        }


def build_market_value_contract(
    *,
    comparables: list[dict[str, Any]] | None = None,
    basis: MarketValueBasis = "MANUAL_REFERENCE",
    source: str | None = None,
    observed_at: str | None = None,
) -> dict[str, Any]:
    comps = list(comparables or [])
    damaged = [c for c in comps if c.get("damaged") is True]
    undamaged = [c for c in comps if c.get("damaged") is False]

    guardrails = [
        "no_market_model_training",
        "no_scraping",
        "comparables_must_have_provenance",
    ]
    if basis == "DAMAGED_COMPARABLES":
        guardrails.append("do_not_subtract_repair_cost_again_when_basis_already_damaged")
    if basis == "UNDAMAGED_COMPARABLES":
        guardrails.append("repair_cost_may_be_considered_separately_in_future")

    return {
        "status": "contract_only",
        "basis": basis,
        "source": source,
        "observed_at": observed_at,
        "comparables": comps,
        "summary": {
            "count": len(comps),
            "damaged_count": len(damaged),
            "undamaged_count": len(undamaged),
            "unknown_damage_state_count": len(comps) - len(damaged) - len(undamaged),
        },
        "guardrails": guardrails,
        "notes": [
            "Market value is not computed in P1.1.",
            "Comparables require source and observation date before use.",
        ],
    }
