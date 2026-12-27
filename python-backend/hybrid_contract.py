"""Versioned API contract for the experimental hybrid assessment (P1.0).

Contract version: ``p10.hybrid.v1``. Damage objects reuse the P0.9 damage
contract. Nothing here may fabricate data: unknown fields stay null/empty,
``repair_cost`` is always null (pricing engine is out of scope for P1.0).

The contract must never expose secrets, internal API credentials or absolute
local filesystem paths.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

CONTRACT_VERSION = "p10.hybrid.v1"

ProcessingStatus = Literal[
    "ok",                    # full result
    "partial",               # some sources unavailable -> partial result, not hidden
    "needs_new_photo",       # quality gate rejected the photo
    "demo",                  # demo result from matched cached evidence (explicitly marked)
    "failed",                # honest failure, no fabricated result
]

ClaimStatus = Literal["confirmed", "probable", "uncertain", "rejected"]


class SourceAvailability(BaseModel):
    cv_available: bool = False
    llm_available: bool = False
    cv_error: str | None = None
    llm_error: str | None = None
    demo_mode: bool = False
    demo_source: str | None = None


class PhotoQuality(BaseModel):
    format: str
    width: int
    height: int
    bytes: int
    quality_gate_ok: bool
    warnings: list[str] = Field(default_factory=list)


class DamageItemContract(BaseModel):
    """P0.9 stable damage contract exposed through the v1 API."""

    damage_id: str
    vehicle_part: str
    part_raw: str | None = None
    part_cv_supported: bool = False
    damage_type: str
    side: str = "unspecified"
    severity: str | None = None
    severity_unknown: bool = True
    bbox_xyxy: list[float] | None = None   # only from CV; null for LLM-only
    mask_present: bool = False
    confidence_status: ClaimStatus
    reason_codes: list[str] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    evidence: dict[str, Any] = Field(default_factory=dict)
    needs_user_confirmation: bool = True
    needs_additional_photos: bool = False
    repair_eligibility: str
    repair_cost: None = None
    is_calibrated_probability: bool = False
    # Filled only in the derived final assessment after user review:
    user_status: str | None = None
    user_overrides: dict[str, Any] | None = None


class PhotoResult(BaseModel):
    photo_id: str
    processing_status: ProcessingStatus
    photo_quality: PhotoQuality | None = None
    primary_findings: list[DamageItemContract] = Field(default_factory=list)
    additional_candidates: list[DamageItemContract] = Field(default_factory=list)
    conflicts: list[DamageItemContract] = Field(default_factory=list)
    rejected_candidates: list[DamageItemContract] = Field(default_factory=list)
    needs_additional_photos: bool = False
    needs_user_confirmation: bool = True
    processing_errors: list[str] = Field(default_factory=list)
    processing_time_ms: float = 0.0
    pipeline_version: str = "p10.hybrid.v1"
    model_versions: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    uncertainty: dict[str, Any] = Field(default_factory=dict)


class CrossPhotoLink(BaseModel):
    """A *possible* relation between findings on different photos.

    Never asserted as identity: requires user confirmation/decision.
    """

    link_id: str
    photo_id_a: str
    damage_id_a: str
    photo_id_b: str
    damage_id_b: str
    relation: str = "possible_duplicate"   # same part+type seen on two photos
    basis: list[str] = Field(default_factory=list)
    needs_user_decision: bool = True       # user may merge or split
    user_decision: str | None = None       # merge | split (recorded separately)


class VehicleInfoInput(BaseModel):
    """Vehicle identification for the future pricing engine input (optional).

    All fields are optional; missing data must remain unknown (never guessed).
    """

    make: str | None = Field(default=None, max_length=60)
    model: str | None = Field(default=None, max_length=60)
    generation: str | None = Field(default=None, max_length=60)
    restyle: str | None = Field(default=None, max_length=60)
    year: int | None = Field(default=None, ge=1900, le=2100)
    trim: str | None = Field(default=None, max_length=80)
    engine: str | None = Field(default=None, max_length=80)
    power_hp: int | None = Field(default=None, ge=0, le=2000)
    transmission: str | None = Field(default=None, max_length=40)
    drive: str | None = Field(default=None, max_length=20)
    body: str | None = Field(default=None, max_length=40)
    mileage: int | None = Field(default=None, ge=0, le=5000000)
    region: str | None = Field(default=None, max_length=80)
    city: str | None = Field(default=None, max_length=80)
    vin: str | None = Field(default=None, max_length=32)
    # Backward-compatible alias used by P1.0 payloads.
    modification: str | None = Field(default=None, max_length=60)


class ModelVersions(BaseModel):
    pipeline_version: str = CONTRACT_VERSION
    fusion_engine: str | None = None
    cv_pipeline: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None
    llm_mode: str | None = None


class AssumedRepairOperation(BaseModel):
    """A coarse, justified assumption only — no price, no norm-hours, no materials."""

    damage_id: str
    operation: str
    basis: list[str] = Field(default_factory=list)
    is_final: bool = False
    requires_inspection: bool = True


class PricingPrepContract(BaseModel):
    """Input contract for a future pricing engine. No cost calculation here."""

    contract_version: str = CONTRACT_VERSION
    vehicle: VehicleInfoInput | None = None
    confirmed_damages: list[dict[str, Any]] = Field(default_factory=list)
    body_parts: list[str] = Field(default_factory=list)
    assumed_repair_operations: list[AssumedRepairOperation] = Field(default_factory=list)
    needs_additional_diagnostics: bool = True
    diagnostics_reasons: list[str] = Field(default_factory=list)
    repair_cost: None = None
    note: str = "pricing_engine_not_implemented_no_prices_or_norm_hours"


class HybridAssessmentResponse(BaseModel):
    contract_version: str = CONTRACT_VERSION
    assessment_id: str
    vehicle_id: str | None = None
    vehicle: VehicleInfoInput | None = None
    processing_status: ProcessingStatus
    demo: bool = False
    photos: list[PhotoResult] = Field(default_factory=list)
    cross_photo_links: list[CrossPhotoLink] = Field(default_factory=list)
    source_availability: SourceAvailability
    needs_additional_photos: bool = False
    needs_user_confirmation: bool = True
    processing_errors: list[str] = Field(default_factory=list)
    pipeline_version: str = CONTRACT_VERSION
    model_versions: ModelVersions
    processing_time_ms: float = 0.0
    processing_time: float = 0.0
    repair_cost: None = None
    repair_cost_note: str = "repair_cost_not_computed_pricing_engine_pending"
    pricing_prep: PricingPrepContract | None = None
    user_review: dict[str, Any] | None = None


class HybridAssessmentCreated(HybridAssessmentResponse):
    """Creation response: includes the one-time ownership token."""

    owner_token: str


class ReviewAction(BaseModel):
    """One human-in-the-loop action. User input is NOT expert ground truth."""

    action: Literal[
        "confirm",
        "reject",
        "change_type",
        "change_part",
        "change_side",
        "add_damage",
        "request_new_photo",
        "resolve_cross_photo_link",
    ]
    photo_id: str = Field(min_length=1, max_length=64)
    damage_id: str | None = Field(default=None, max_length=320)
    link_id: str | None = Field(default=None, max_length=320)
    new_value: str | None = Field(default=None, max_length=120)
    comment: str | None = Field(default=None, max_length=500)
    new_damage: dict[str, Any] | None = None  # payload for add_damage


class ReviewResponse(BaseModel):
    assessment_id: str
    original_ai_result: HybridAssessmentResponse
    corrections: list[dict[str, Any]]
    final_assessment: HybridAssessmentResponse
    meta: dict[str, Any]
    revision: int = 0


class HybridStatusResponse(BaseModel):
    contract_version: str = CONTRACT_VERSION
    pipeline_version: str = CONTRACT_VERSION
    enabled: bool
    allowed_modes: list[str]
    external_ai_enabled: bool
    legacy_default_unchanged: bool = True


__all__ = [
    "AssumedRepairOperation",
    "CONTRACT_VERSION",
    "ClaimStatus",
    "CrossPhotoLink",
    "DamageItemContract",
    "HybridAssessmentCreated",
    "HybridAssessmentResponse",
    "HybridStatusResponse",
    "ModelVersions",
    "PhotoQuality",
    "PhotoResult",
    "PricingPrepContract",
    "ProcessingStatus",
    "ReviewAction",
    "ReviewResponse",
    "SourceAvailability",
    "VehicleInfoInput",
]
