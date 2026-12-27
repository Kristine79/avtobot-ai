"""Parts catalog / taxonomy bridge for pricing foundation (P1.1).

Links existing damage/part taxonomy to pricing-oriented part records.
No OEM numbers are invented. Applicability must be explicit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pricing_foundation import ApplicabilityStatus, PartCondition

# Canonical parts aligned with existing detector taxonomy.
CANONICAL_PARTS: dict[str, dict[str, Any]] = {
    "front_bumper": {"name_ru": "Передний бампер", "name_en": "Front bumper"},
    "back_bumper": {"name_ru": "Задний бампер", "name_en": "Rear bumper"},
    "hood": {"name_ru": "Капот", "name_en": "Hood"},
    "front_glass": {"name_ru": "Лобовое стекло", "name_en": "Windshield"},
    "back_glass": {"name_ru": "Заднее стекло", "name_en": "Rear glass"},
    "front_light": {"name_ru": "Передняя фара", "name_en": "Front light"},
    "back_light": {"name_ru": "Задний фонарь", "name_en": "Rear light"},
    "front_door": {"name_ru": "Передняя дверь", "name_en": "Front door"},
    "back_door": {"name_ru": "Задняя дверь", "name_en": "Rear door"},
    "trunk_or_tailgate": {"name_ru": "Крышка багажника/дверь багажника", "name_en": "Trunk or tailgate"},
    "mirror": {"name_ru": "Зеркало", "name_en": "Mirror"},
    "wheel": {"name_ru": "Колесо", "name_en": "Wheel"},
    "roof": {"name_ru": "Крыша", "name_en": "Roof"},
    "fender": {"name_ru": "Крыло", "name_en": "Fender"},
    "quarter_panel": {"name_ru": "Заднее крыло/четверть", "name_en": "Quarter panel"},
    "sill": {"name_ru": "Порог", "name_en": "Sill"},
    "body_shell": {"name_ru": "Кузов (геометрия)", "name_en": "Body shell"},
    "unknown": {"name_ru": "Не определено", "name_en": "Unknown"},
}

# Map raw/legacy labels to canonical ids.
RAW_PART_ALIASES: dict[str, str] = {
    "front_left_fender": "fender",
    "front_right_fender": "fender",
    "rear_left_fender": "quarter_panel",
    "rear_right_fender": "quarter_panel",
    "left_sill": "sill",
    "right_sill": "sill",
    "rocker_panel": "sill",
    "trunk_lid": "trunk_or_tailgate",
    "front_left_door": "front_door",
    "front_right_door": "front_door",
    "back_left_door": "back_door",
    "rear_left_door": "back_door",
    "back_right_door": "back_door",
    "rear_right_door": "back_door",
    "front_left_light": "front_light",
    "front_right_light": "front_light",
    "back_left_light": "back_light",
    "back_right_light": "back_light",
    "left_mirror": "mirror",
    "right_mirror": "mirror",
    "tailgate": "trunk_or_tailgate",
    "trunk": "trunk_or_tailgate",
    "rear_bumper": "back_bumper",
    "windshield": "front_glass",
    "rear_glass": "back_glass",
}


def normalize_part(raw_part_name: str | None) -> str:
    raw = (raw_part_name or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not raw:
        return "unknown"
    if raw in CANONICAL_PARTS:
        return raw
    if raw in RAW_PART_ALIASES:
        return RAW_PART_ALIASES[raw]
    return raw if raw in CANONICAL_PARTS else "unknown"


def normalize_article(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = "".join(ch for ch in str(value).upper().strip() if ch.isalnum())
    return cleaned or None


def normalize_oem_number(value: str | None) -> str | None:
    # OEM numbers are normalized but never invented.
    return normalize_article(value)


@dataclass(frozen=True)
class PartCatalogRecord:
    canonical_part: str
    raw_part_name: str | None
    vehicle_compatibility: dict[str, Any]
    side: str = "unspecified"
    oem_number: str | None = None
    manufacturer: str | None = None
    article: str | None = None
    condition: PartCondition = "UNKNOWN"
    source: str | None = None
    applicability_evidence: list[str] = None  # type: ignore[assignment]
    applicability_status: ApplicabilityStatus = "unknown"

    def __post_init__(self) -> None:
        if self.applicability_evidence is None:
            object.__setattr__(self, "applicability_evidence", [])

    def to_dict(self) -> dict[str, Any]:
        return {
            "canonical_part": normalize_part(self.canonical_part),
            "raw_part_name": self.raw_part_name,
            "vehicle_compatibility": dict(self.vehicle_compatibility),
            "side": self.side or "unspecified",
            "oem_number": normalize_oem_number(self.oem_number),
            "manufacturer": self.manufacturer,
            "article": normalize_article(self.article),
            "condition": self.condition,
            "source": self.source,
            "applicability_evidence": list(self.applicability_evidence or []),
            "applicability_status": self.applicability_status,
        }


def compatibility_key(vehicle: dict[str, Any] | None) -> dict[str, Any]:
    v = vehicle or {}
    # Only explicit fields; never guess.
    return {
        "make": (v.get("make") or None),
        "model": (v.get("model") or None),
        "generation": (v.get("generation") or None),
        "restyle": (v.get("restyle") or None),
        "year": v.get("year"),
        "trim": (v.get("trim") or None),
        "body": (v.get("body") or None),
        "engine": (v.get("engine") or None),
        "drive": (v.get("drive") or None),
    }


def evaluate_applicability(record: PartCatalogRecord, vehicle: dict[str, Any] | None) -> dict[str, Any]:
    """Conservative applicability check. Unknown != confirmed."""
    v = compatibility_key(vehicle)
    r = record.vehicle_compatibility or {}
    evidence: list[str] = []
    mismatches: list[str] = []

    for field in ("make", "model", "generation", "restyle", "body", "engine", "drive"):
        rv = r.get(field)
        vv = v.get(field)
        if rv is None or rv == "":
            continue
        if vv is None or vv == "":
            evidence.append(f"vehicle_{field}_unknown")
            continue
        if str(rv).strip().lower() == str(vv).strip().lower():
            evidence.append(f"{field}_match")
        else:
            mismatches.append(field)

    # Year range support.
    year = v.get("year")
    y_from = r.get("year_from")
    y_to = r.get("year_to")
    if year is not None and (y_from is not None or y_to is not None):
        try:
            yi = int(year)
            if y_from is not None and yi < int(y_from):
                mismatches.append("year_below_range")
            elif y_to is not None and yi > int(y_to):
                mismatches.append("year_above_range")
            else:
                evidence.append("year_in_range")
        except (TypeError, ValueError):
            evidence.append("year_unparseable")

    if mismatches:
        status: ApplicabilityStatus = "mismatch"
    elif evidence and not any(e.endswith("_unknown") for e in evidence):
        status = "confirmed"
    elif evidence:
        status = "likely"
    else:
        status = "unknown"

    if record.side and record.side != "unspecified":
        evidence.append(f"side:{record.side}")
    if record.oem_number:
        evidence.append("oem_number_present")
    elif record.article:
        evidence.append("article_present")

    return {
        "status": status,
        "evidence": evidence,
        "mismatches": mismatches,
        "requires_manual_confirmation": status in {"unknown", "likely", "mismatch"},
        "notes": [
            "Applicability is conservative; unknown vehicle fields do not confirm fitment.",
            "One body part may have multiple valid OEM/articles by generation/restyle/trim/options.",
        ],
    }
