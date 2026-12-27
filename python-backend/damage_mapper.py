"""Damage-to-part spatial mapping engine (P0.6 research prototype).

Combines damage detections from the P0.5 Fusion Engine with car parts masks
from ``parts_detector.py``. Mapping is explicitly heuristic and uncalibrated:

* If a damage instance mask is available (e.g. CarDD mask in Fusion output),
  overlap is computed in mask space and the fraction of the damage mask inside
  each part mask is reported.
* If only a bounding box is available, the bbox is used as a spatial region.
  We never turn an approximate damage bbox into a fake segmentation mask.
* Side is never inferred from pixel position; only part labels returned by the
  parts model are used.
* Confirmed mappings require mask-based evidence; bbox-only matches can be at
  most "probable". Ambiguous/weak/unassigned/unavailable cases are surfaced
  for manual review instead of being silently guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Iterable, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MappingStatus = Literal[
    "confirmed", "probable", "ambiguous", "unassigned", "unavailable"
]


@dataclass(frozen=True)
class MappingConfig:
    min_overlap: float = 0.10
    probable_overlap: float = 0.30
    confirmed_overlap: float = 0.60
    junction_overlap: float = 0.20
    confirmed_margin: float = 0.25
    ambiguous_margin: float = 0.20
    min_part_confidence: float = 0.20
    bbox_only_confidence_factor: float = 0.85
    probable_min_mapping_confidence: float = 0.25
    confirmed_min_mapping_confidence: float = 0.45
    overlapped_part_threshold: float = 0.30


@dataclass
class DamageRegion:
    index: int
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    mask: np.ndarray | None = None
    sources: list[Any] = field(default_factory=list)
    source_kind: str = "fused"

    @property
    def has_mask(self) -> bool:
        return self.mask is not None

    @property
    def mask_area(self) -> int | None:
        return int(self.mask.sum()) if self.mask is not None else None


@dataclass
class PartMatch:
    part_label: str
    part_canonical_id: str
    part_name_en: str
    part_name_ru: str
    part_confidence: float
    overlap_ratio: float
    damage_mask_inside_part_ratio: float | None
    damage_bbox_fraction_covered_by_part: float
    part_mask_coverage_by_damage: float | None
    bbox_iou: float
    mapping_confidence: float
    spatial_basis: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "part_label": self.part_label,
            "part_canonical_id": self.part_canonical_id,
            "part_name_en": self.part_name_en,
            "part_name_ru": self.part_name_ru,
            "part_confidence": round(float(self.part_confidence), 4),
            "overlap_ratio": round(float(self.overlap_ratio), 4),
            "damage_mask_inside_part_ratio": (
                None
                if self.damage_mask_inside_part_ratio is None
                else round(float(self.damage_mask_inside_part_ratio), 4)
            ),
            "damage_bbox_fraction_covered_by_part": round(
                float(self.damage_bbox_fraction_covered_by_part), 4
            ),
            "part_mask_coverage_by_damage": (
                None
                if self.part_mask_coverage_by_damage is None
                else round(float(self.part_mask_coverage_by_damage), 4)
            ),
            "bbox_iou": round(float(self.bbox_iou), 4),
            "mapping_confidence": round(float(self.mapping_confidence), 4),
            "spatial_basis": self.spatial_basis,
            "reasons": list(self.reasons),
        }


@dataclass
class DamagePartMapping:
    damage_index: int
    damage_label: str
    damage_confidence: float
    damage_bbox_xyxy: tuple[float, float, float, float]
    damage_has_mask: bool
    primary_part: PartMatch | None
    alternatives: list[PartMatch]
    status: MappingStatus
    needs_review: bool
    mapping_confidence: float | None
    reasons: list[str]

    @property
    def primary_part_label(self) -> str | None:
        return self.primary_part.part_label if self.primary_part else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "damage_index": self.damage_index,
            "damage_label": self.damage_label,
            "damage_confidence": round(float(self.damage_confidence), 4),
            "damage_bbox_xyxy": [round(float(v), 2) for v in self.damage_bbox_xyxy],
            "damage_has_mask": self.damage_has_mask,
            "status": self.status,
            "needs_review": self.needs_review,
            "mapping_confidence": (
                None
                if self.mapping_confidence is None
                else round(float(self.mapping_confidence), 4)
            ),
            "primary_part": None if self.primary_part is None else self.primary_part.to_dict(),
            "alternatives": [m.to_dict() for m in self.alternatives],
            "reasons": list(self.reasons),
            "is_calibrated_probability": False,
        }


@dataclass
class MappingResult:
    mappings: list[DamagePartMapping]
    parts_available: bool
    warnings: list[str] = field(default_factory=list)

    @property
    def ambiguous_count(self) -> int:
        return sum(1 for m in self.mappings if m.status == "ambiguous")

    @property
    def needs_review_count(self) -> int:
        return sum(1 for m in self.mappings if m.needs_review)

    @property
    def unassigned_count(self) -> int:
        return sum(1 for m in self.mappings if m.status == "unassigned")

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for m in self.mappings:
            counts[m.status] = counts.get(m.status, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "parts_available": self.parts_available,
            "status_counts": self.status_counts(),
            "ambiguous_count": self.ambiguous_count,
            "needs_review_count": self.needs_review_count,
            "unassigned_count": self.unassigned_count,
            "warnings": list(self.warnings),
            "mappings": [m.to_dict() for m in self.mappings],
        }


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def bbox_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def bbox_intersection_area(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_iou(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    inter = bbox_intersection_area(a, b)
    if inter <= 0:
        return 0.0
    union = bbox_area(a) + bbox_area(b) - inter
    return inter / union if union > 0 else 0.0


def mask_intersection_area(mask_a: np.ndarray, mask_b: np.ndarray) -> int:
    if mask_a.shape != mask_b.shape:
        return 0
    return int(np.logical_and(mask_a.astype(bool), mask_b.astype(bool)).sum())


def part_overlap_flags(parts: Iterable[Any], threshold: float) -> dict[int, list[str]]:
    """Find part masks that substantially overlap each other (occlusion proxy).

    This is only a proxy based on predicted instance masks; it cannot prove
    physical occlusion. Returned map keys are part ids (id(part)).
    """
    plist = [p for p in parts if getattr(p, "is_car_part", True)]
    flags: dict[int, list[str]] = {id(p): [] for p in plist}
    for i in range(len(plist)):
        for j in range(i + 1, len(plist)):
            a, b = plist[i], plist[j]
            ma, mb = a.mask, b.mask
            if ma is None or mb is None or ma.shape != mb.shape:
                continue
            inter = mask_intersection_area(ma, mb)
            if inter <= 0:
                continue
            min_area = min(int(ma.sum()), int(mb.sum()))
            if min_area <= 0:
                continue
            ratio = inter / min_area
            if ratio >= threshold:
                flags[id(a)].append(f"{b.label}:{ratio:.2f}")
                flags[id(b)].append(f"{a.label}:{ratio:.2f}")
    return flags


def _mask_area_inside_bbox(mask: np.ndarray, bbox: tuple[float, float, float, float]) -> int:
    m = mask.astype(bool)
    h, w = m.shape[:2]
    x1 = int(max(0, np.floor(bbox[0])))
    y1 = int(max(0, np.floor(bbox[1])))
    x2 = int(min(w, np.ceil(bbox[2])))
    y2 = int(min(h, np.ceil(bbox[3])))
    if x2 <= x1 or y2 <= y1:
        return 0
    return int(m[y1:y2, x1:x2].sum())


def compute_overlap(
    damage_mask: np.ndarray | None,
    damage_bbox: tuple[float, float, float, float],
    part_mask: np.ndarray | None,
    part_bbox: tuple[float, float, float, float],
) -> dict[str, Any]:
    """Compute spatial overlap metrics without fabricating damage masks."""
    d_area = bbox_area(damage_bbox)
    b_iou = bbox_iou(damage_bbox, part_bbox)
    damage_mask_inside: float | None = None
    part_mask_coverage: float | None = None
    damage_bbox_fraction: float = 0.0
    overlap: float = 0.0
    basis = "damage_bbox+part_bbox"

    if part_mask is not None:
        p_area = int(part_mask.sum())
        # Fraction of damage bbox covered by the part mask (always computable).
        inter_box_mask = _mask_area_inside_bbox(part_mask, damage_bbox)
        damage_bbox_fraction = inter_box_mask / d_area if d_area > 0 else 0.0
        if damage_mask is not None and damage_mask.shape == part_mask.shape:
            inter = mask_intersection_area(damage_mask, part_mask)
            dm_area = int(damage_mask.sum())
            damage_mask_inside = inter / dm_area if dm_area > 0 else 0.0
            part_mask_coverage = inter / p_area if p_area > 0 else 0.0
            overlap = damage_mask_inside
            basis = "damage_mask+part_mask"
        else:
            overlap = damage_bbox_fraction
            basis = "damage_bbox+part_mask"
    else:
        inter = bbox_intersection_area(damage_bbox, part_bbox)
        damage_bbox_fraction = inter / d_area if d_area > 0 else 0.0
        overlap = damage_bbox_fraction
        basis = "damage_bbox+part_bbox"

    return {
        "overlap_ratio": float(np.clip(overlap, 0.0, 1.0)),
        "damage_mask_inside_part_ratio": damage_mask_inside,
        "damage_bbox_fraction_covered_by_part": float(
            np.clip(damage_bbox_fraction, 0.0, 1.0)
        ),
        "part_mask_coverage_by_damage": part_mask_coverage,
        "bbox_iou": float(b_iou),
        "spatial_basis": basis,
    }


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------


def _coerce_damages(damages: Any) -> list[DamageRegion]:
    if damages is None:
        return []
    if hasattr(damages, "fused"):
        items = list(damages.fused)
    elif isinstance(damages, (list, tuple)):
        items = list(damages)
    else:
        items = [damages]

    regions: list[DamageRegion] = []
    for idx, item in enumerate(items):
        if isinstance(item, DamageRegion):
            item.index = idx
            regions.append(item)
            continue
        if isinstance(item, dict):
            bbox_raw = item.get("bbox_xyxy") or item.get("bbox")
            if bbox_raw is None:
                continue
            bbox = tuple(float(v) for v in bbox_raw[:4])
            mask = item.get("mask")
            regions.append(
                DamageRegion(
                    index=idx,
                    label=str(item.get("label", "damage")),
                    confidence=float(item.get("confidence", 0.0)),
                    bbox_xyxy=bbox,
                    mask=np.asarray(mask, dtype=bool) if mask is not None else None,
                    sources=list(item.get("sources", [])),
                    source_kind="dict",
                )
            )
            continue
        # FusedDetection / Finding duck typing.
        if hasattr(item, "bbox_xyxy"):
            bbox_raw = item.bbox_xyxy
            # FusedDetection stores tuple; Pydantic Finding stores list.
            bbox = tuple(float(v) for v in bbox_raw[:4])
            mask = getattr(item, "mask", None)
            regions.append(
                DamageRegion(
                    index=idx,
                    label=str(getattr(item, "label", "damage")),
                    confidence=float(getattr(item, "confidence", 0.0)),
                    bbox_xyxy=bbox,
                    mask=np.asarray(mask, dtype=bool) if mask is not None else None,
                    sources=list(getattr(item, "sources", []) or []),
                    source_kind="fused" if mask is not None or hasattr(item, "reasons") else "finding",
                )
            )
    return regions


# ---------------------------------------------------------------------------
# Mapping engine
# ---------------------------------------------------------------------------


def map_damage_to_parts(
    damages: Any,
    parts: Iterable[Any] | None,
    *,
    config: MappingConfig | None = None,
    parts_available: bool = True,
    extra_warnings: Iterable[str] | None = None,
) -> MappingResult:
    cfg = config or MappingConfig()
    warnings = list(extra_warnings or [])
    regions = _coerce_damages(damages)

    if not parts_available or parts is None:
        warnings.append("part_detector_unavailable")
        mappings = [
            DamagePartMapping(
                damage_index=r.index,
                damage_label=r.label,
                damage_confidence=r.confidence,
                damage_bbox_xyxy=r.bbox_xyxy,
                damage_has_mask=r.mask is not None,
                primary_part=None,
                alternatives=[],
                status="unavailable",
                needs_review=True,
                mapping_confidence=None,
                reasons=["part_detector_unavailable"],
            )
            for r in regions
        ]
        return MappingResult(mappings=mappings, parts_available=False, warnings=warnings)

    part_list = [
        p for p in parts
        if getattr(p, "is_car_part", True)
        and float(getattr(p, "confidence", 0.0)) >= cfg.min_part_confidence
    ]
    overlap_flags = part_overlap_flags(part_list, cfg.overlapped_part_threshold)

    mappings: list[DamagePartMapping] = []
    for region in regions:
        raw_matches: list[PartMatch] = []
        for part in part_list:
            p_mask = getattr(part, "mask", None)
            p_bbox = tuple(float(v) for v in part.bbox_xyxy)
            metrics = compute_overlap(region.mask, region.bbox_xyxy, p_mask, p_bbox)
            if metrics["overlap_ratio"] < cfg.min_overlap:
                continue
            part_conf = float(part.confidence)
            part_factor = 0.5 + 0.5 * float(np.clip(part_conf, 0.0, 1.0))
            mapping_conf = metrics["overlap_ratio"] * part_factor
            if region.mask is None or metrics["spatial_basis"] != "damage_mask+part_mask":
                mapping_conf *= cfg.bbox_only_confidence_factor
            mapping_conf = float(np.clip(mapping_conf, 0.0, 1.0))

            reasons = [f"overlap:{metrics['overlap_ratio']:.3f}", metrics["spatial_basis"]]
            if region.mask is None:
                reasons.append("damage_mask_not_available_bbox_used")
            elif metrics["spatial_basis"] != "damage_mask+part_mask":
                reasons.append("mask_shape_mismatch_bbox_used")
            overlapped_by = overlap_flags.get(id(part), [])
            if overlapped_by:
                reasons.append("part_mask_overlaps_another_part:" + ",".join(overlapped_by))

            raw_matches.append(
                PartMatch(
                    part_label=part.label,
                    part_canonical_id=getattr(part, "canonical_id", part.label),
                    part_name_en=getattr(part, "name_en", part.label),
                    part_name_ru=getattr(part, "name_ru", part.label),
                    part_confidence=part_conf,
                    overlap_ratio=metrics["overlap_ratio"],
                    damage_mask_inside_part_ratio=metrics[
                        "damage_mask_inside_part_ratio"
                    ],
                    damage_bbox_fraction_covered_by_part=metrics[
                        "damage_bbox_fraction_covered_by_part"
                    ],
                    part_mask_coverage_by_damage=metrics[
                        "part_mask_coverage_by_damage"
                    ],
                    bbox_iou=metrics["bbox_iou"],
                    mapping_confidence=mapping_conf,
                    spatial_basis=metrics["spatial_basis"],
                    reasons=reasons,
                )
            )

        raw_matches.sort(
            key=lambda m: (
                -m.mapping_confidence,
                -m.overlap_ratio,
                -m.bbox_iou,
                m.part_label,
            )
        )

        if not raw_matches:
            mappings.append(
                DamagePartMapping(
                    damage_index=region.index,
                    damage_label=region.label,
                    damage_confidence=region.confidence,
                    damage_bbox_xyxy=region.bbox_xyxy,
                    damage_has_mask=region.mask is not None,
                    primary_part=None,
                    alternatives=[],
                    status="unassigned",
                    needs_review=True,
                    mapping_confidence=None,
                    reasons=[
                        "no_overlapping_recognized_part"
                        if part_list
                        else "no_parts_detected_by_model"
                    ],
                )
            )
            continue

        primary = raw_matches[0]
        alternatives = raw_matches[1:]
        second = alternatives[0] if alternatives else None
        reasons: list[str] = []
        status: MappingStatus
        needs_review: bool

        part_overlap_suspect = any(
            r.startswith("part_mask_overlaps_another_part:") for r in primary.reasons
        )
        mask_based = primary.spatial_basis == "damage_mask+part_mask"
        margin = (
            primary.overlap_ratio - second.overlap_ratio
            if second is not None
            else primary.overlap_ratio
        )

        if second is not None and (
            second.overlap_ratio >= cfg.junction_overlap
            or margin < cfg.ambiguous_margin
        ):
            status = "ambiguous"
            needs_review = True
            reasons.append("damage_spans_multiple_parts")
            reasons.append(
                f"part_margin:{margin:.3f}<{cfg.ambiguous_margin:.2f}"
                if margin < cfg.ambiguous_margin
                else f"second_part_overlap:{second.overlap_ratio:.3f}"
            )
        elif (
            mask_based
            and primary.overlap_ratio >= cfg.confirmed_overlap
            and primary.mapping_confidence >= cfg.confirmed_min_mapping_confidence
            and margin >= cfg.confirmed_margin
            and not part_overlap_suspect
        ):
            status = "confirmed"
            needs_review = False
            reasons.append("strong_mask_overlap")
            reasons.append("unique_part_match")
        elif (
            primary.overlap_ratio >= cfg.probable_overlap
            and primary.mapping_confidence >= cfg.probable_min_mapping_confidence
        ):
            status = "probable"
            needs_review = True
            reasons.append("moderate_overlap_or_bbox_only")
            if not mask_based:
                reasons.append("bbox_only_cannot_confirm_part")
            if part_overlap_suspect:
                reasons.append("part_mask_overlap_suspect")
        else:
            status = "ambiguous"
            needs_review = True
            reasons.append("weak_overlap_needs_review")

        mappings.append(
            DamagePartMapping(
                damage_index=region.index,
                damage_label=region.label,
                damage_confidence=region.confidence,
                damage_bbox_xyxy=region.bbox_xyxy,
                damage_has_mask=region.mask is not None,
                primary_part=primary,
                alternatives=alternatives,
                status=status,
                needs_review=needs_review,
                mapping_confidence=primary.mapping_confidence,
                reasons=reasons,
            )
        )

    if any(m.status == "ambiguous" for m in mappings):
        warnings.append(
            f"ambiguous_damage_part_mappings:{sum(1 for m in mappings if m.status == 'ambiguous')}"
        )
    if any(m.status == "unassigned" for m in mappings):
        warnings.append(
            f"unassigned_damage_part_mappings:{sum(1 for m in mappings if m.status == 'unassigned')}"
        )
    if any(m.status == "unavailable" for m in mappings):
        warnings.append("part_detector_unavailable")
    return MappingResult(mappings=mappings, parts_available=True, warnings=warnings)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

PART_PALETTE = [
    (255, 99, 132),
    (54, 162, 235),
    (255, 206, 86),
    (75, 192, 192),
    (153, 102, 255),
    (255, 159, 64),
    (199, 199, 199),
    (83, 102, 255),
    (40, 200, 120),
    (220, 80, 220),
    (0, 180, 255),
    (180, 140, 60),
]

STATUS_COLORS = {
    "confirmed": (0, 230, 90),
    "probable": (255, 190, 0),
    "ambiguous": (255, 220, 0),
    "unassigned": (255, 80, 80),
    "unavailable": (180, 180, 180),
}


def draw_damage_mapping_debug(
    image_bytes: bytes,
    parts: Iterable[Any] | None,
    mapping_result: MappingResult,
    *,
    damages: Any = None,
    title: str | None = None,
) -> bytes:
    """Draw part masks/labels, damage boxes/masks, links and uncertainty."""
    with Image.open(BytesIO(image_bytes)) as img:
        base = img.convert("RGB")
    width, height = base.size
    plist = list(parts or [])
    regions = _coerce_damages(damages) if damages is not None else []

    panel_h = 130 + 30 * max(1, len(mapping_result.mappings))
    canvas = Image.new("RGB", (width, height + panel_h), (25, 25, 25))
    canvas.paste(base, (0, 0))
    arr = np.asarray(canvas, dtype=np.float32).copy()

    # Part masks with translucent color.
    for idx, part in enumerate(plist):
        if not getattr(part, "is_car_part", True):
            continue
        mask = getattr(part, "mask", None)
        if mask is None or mask.shape != (height, width):
            continue
        color = np.array(PART_PALETTE[part.class_id % len(PART_PALETTE)], dtype=np.float32)
        arr[:height][mask.astype(bool)] = (
            0.72 * arr[:height][mask.astype(bool)] + 0.28 * color
        )
    canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # Part boxes and labels.
    for part in plist:
        if not getattr(part, "is_car_part", True):
            continue
        color = PART_PALETTE[part.class_id % len(PART_PALETTE)]
        x1, y1, x2, y2 = part.bbox_xyxy
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        tag = f"{part.label} {part.confidence:.2f}"
        draw.rectangle([x1, max(0, y1), x1 + 7 * len(tag), max(12, y1 + 13)], fill=(0, 0, 0))
        draw.text((x1 + 2, max(1, y1 + 1)), tag, fill=color, font=font)

    # Damage masks (if CarDD mask present) as outline.
    for region in regions:
        if region.mask is not None and region.mask.shape == (height, width):
            m = region.mask.astype(bool)
            inner = np.zeros_like(m)
            inner[1:-1, 1:-1] = (
                m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
            )
            outline = m & ~inner
            arr2 = np.asarray(canvas, dtype=np.float32).copy()
            arr2[:height][outline] = [255, 40, 220]
            canvas = Image.fromarray(np.clip(arr2, 0, 255).astype(np.uint8), mode="RGB")
            draw = ImageDraw.Draw(canvas)

    # Damage boxes + links to primary part.
    for mapping in mapping_result.mappings:
        color = STATUS_COLORS.get(mapping.status, (255, 255, 255))
        x1, y1, x2, y2 = mapping.damage_bbox_xyxy
        draw.rectangle([x1, y1, x2, y2], outline=(255, 40, 40), width=2)
        if mapping.primary_part is not None:
            # Find matching part bbox by label for link endpoint.
            target = None
            for part in plist:
                if getattr(part, "label", None) == mapping.primary_part.part_label:
                    target = part
                    break
            if target is not None:
                px = (target.bbox_xyxy[0] + target.bbox_xyxy[2]) / 2.0
                py = (target.bbox_xyxy[1] + target.bbox_xyxy[3]) / 2.0
                draw.line([(x1 + x2) / 2.0, (y1 + y2) / 2.0, px, py], fill=color, width=2)
        tag = f"{mapping.damage_label}->{mapping.primary_part_label or '?'} {mapping.status.upper()}"
        ty = max(0.0, y1 - 12.0)
        draw.rectangle([x1, ty, x1 + 7 * len(tag), ty + 12], fill=(0, 0, 0))
        draw.text((x1 + 2, ty), tag, fill=color, font=font)

    # Bottom text panel.
    panel = Image.new("RGB", (width, panel_h), (25, 25, 25))
    pdraw = ImageDraw.Draw(panel)
    y = 5
    pdraw.text((8, y), title or "Car parts + damage-to-part mapping", fill=(255, 255, 255), font=font)
    y += 16
    pdraw.text(
        (8, y),
        "Parts: colored masks/boxes | damage: red box, magenta mask outline | "
        "green=confirmed, orange=probable, yellow=ambiguous, red=unassigned",
        fill=(190, 190, 190),
        font=font,
    )
    y += 20
    for m in mapping_result.mappings:
        color = STATUS_COLORS.get(m.status, (255, 255, 255))
        primary = "none" if m.primary_part is None else (
            f"{m.primary_part.part_label} ({m.primary_part.part_name_en}) "
            f"ov={m.primary_part.overlap_ratio:.2f} "
            f"conf={m.primary_part.mapping_confidence:.2f} "
            f"basis={m.primary_part.spatial_basis}"
        )
        pdraw.text(
            (8, y),
            f"[{m.status}] damage#{m.damage_index} {m.damage_label} -> {primary}",
            fill=color,
            font=font,
        )
        y += 14
        alts = ", ".join(a.part_label for a in m.alternatives[:3]) or "-"
        pdraw.text(
            (16, y),
            f"needs_review={m.needs_review} reasons={'; '.join(m.reasons)} alternatives={alts}",
            fill=(180, 180, 180),
            font=font,
        )
        y += 16
    if not mapping_result.mappings:
        pdraw.text((8, y), "No damage findings to map.", fill=(180, 180, 180), font=font)
    canvas.paste(panel, (0, height))
    out = BytesIO()
    canvas.save(out, format="JPEG", quality=90)
    return out.getvalue()
