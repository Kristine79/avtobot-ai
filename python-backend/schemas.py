from typing import Literal

from pydantic import BaseModel, Field

AssessmentStatus = Literal["needs_new_photo", "detector_unavailable", "ok"]
ImageFormat = Literal["JPEG", "PNG", "WEBP"]


class PhotoInfo(BaseModel):
    format: ImageFormat
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    bytes: int = Field(gt=0)


class Finding(BaseModel):
    class_id: int = Field(ge=0)
    label: str
    damage_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    # Bounding box in original image pixel coordinates: [x1, y1, x2, y2].
    bbox_xyxy: list[float] = Field(min_length=4, max_length=4)


class ModelInfo(BaseModel):
    id: str
    version: str


class PartInfo(BaseModel):
    class_id: int = Field(ge=0)
    label: str
    canonical_id: str
    name_en: str
    name_ru: str
    side: str
    is_car_part: bool
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: list[float] = Field(min_length=4, max_length=4)
    mask_area: int | None = None


class PartMatchInfo(BaseModel):
    part_label: str
    part_canonical_id: str
    part_name_en: str
    part_name_ru: str
    part_confidence: float
    overlap_ratio: float
    damage_mask_inside_part_ratio: float | None = None
    damage_bbox_fraction_covered_by_part: float
    part_mask_coverage_by_damage: float | None = None
    bbox_iou: float
    mapping_confidence: float
    spatial_basis: str
    reasons: list[str]


MappingStatus = Literal[
    "confirmed", "probable", "ambiguous", "unassigned", "unavailable"
]


class DamagePartMappingInfo(BaseModel):
    damage_index: int = Field(ge=0)
    damage_label: str
    damage_confidence: float
    damage_bbox_xyxy: list[float] = Field(min_length=4, max_length=4)
    damage_has_mask: bool
    status: MappingStatus
    needs_review: bool
    mapping_confidence: float | None = None
    primary_part: PartMatchInfo | None = None
    alternatives: list[PartMatchInfo]
    reasons: list[str]
    is_calibrated_probability: bool = False


class AssessmentResult(BaseModel):
    status: AssessmentStatus
    photo: PhotoInfo
    warnings: list[str]
    steps: list[str]
    # None means no evidence (detector unavailable / not run). [] means real run found no damage.
    findings: list[Finding] | None = None
    repair_cost: None = None
    model: ModelInfo | None = None
    # P0.6 experimental full CV pipeline fields (null for legacy modes).
    parts: list[PartInfo] | None = None
    damage_part_mappings: list[DamagePartMappingInfo] | None = None
