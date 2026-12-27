"""Pydantic schemas for the P0.7 multimodal experiment.

These models define the *structured output* expected from a Vision Language
Model (VLM). They intentionally contain no repair cost fields and no hidden
damage claims. ``certainty``/``visible_severity`` are subjective categories,
not calibrated probabilities.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DamageType = Literal[
    "scratch",
    "dent",
    "crack",
    "glass_shatter",
    "lamp_broken",
    "tire_flat",
    "breakage",
    "crushed",
    "paint_damage",
    "unknown",
]
Certainty = Literal["certain", "probable", "uncertain"]
VisibleSeverity = Literal["minor", "moderate", "severe", "unknown"]
ArtifactKind = Literal[
    "none", "glare", "reflection", "shadow", "occlusion", "blur", "other"
]
Visibility = Literal["clear", "partial", "obscured", "uncertain"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VisiblePart(StrictModel):
    part_name: str = Field(
        min_length=1,
        max_length=100,
        description=(
            "Visible car part name in English, e.g. hood, front bumper, "
            "windshield, front left door. Use a generic name if the side "
            "cannot be determined from visible evidence."
        ),
    )
    visibility: Visibility = Field(
        description="How clearly the part is visible in the photo."
    )
    evidence: str = Field(
        min_length=1,
        max_length=300,
        description="Short description of the visual evidence for this part.",
    )


class DamageObservation(StrictModel):
    damage_type: DamageType = Field(
        description=(
            "Visible damage category. Use 'unknown' when the visual evidence "
            "does not allow a confident category."
        )
    )
    part_name: str = Field(
        min_length=1,
        max_length=100,
        description=(
            "Damaged part as visible in the photo. Do not invent a side or "
            "part that cannot be seen."
        ),
    )
    approximate_location: str = Field(
        min_length=1,
        max_length=200,
        description=(
            "Approximate location inside the photo, e.g. 'lower left corner', "
            "'center of the image'. This is a 2D image location, not a guess "
            "about the car side."
        ),
    )
    visible_severity: VisibleSeverity = Field(
        description=(
            "Visible severity category (minor/moderate/severe/unknown). "
            "Subjective category, not a measured or calibrated value."
        )
    )
    certainty: Certainty = Field(
        description=(
            "Subjective certainty category, not a calibrated probability. "
            "Use 'uncertain' for glare/reflection/shadow ambiguity."
        )
    )
    evidence: str = Field(
        min_length=1,
        max_length=400,
        description="What visible evidence supports this observation.",
    )
    artifact_likelihood: ArtifactKind = Field(
        default="none",
        description=(
            "Whether glare, reflection, shadow or occlusion could explain the "
            "appearance instead of real damage."
        ),
    )


class ArtifactNote(StrictModel):
    kind: ArtifactKind = Field(
        description="Type of visual artifact (not damage)."
    )
    location: str = Field(
        min_length=1,
        max_length=200,
        description="Where in the image the artifact is visible.",
    )
    affects_interpretation: bool = Field(
        description="True if the artifact makes damage assessment harder or ambiguous."
    )


class VisionAnalysis(StrictModel):
    schema_version: Literal["p07.vision.v1"] = "p07.vision.v1"
    image_quality: Literal["good", "limited", "insufficient"] = Field(
        description="Overall usability of the photo for visible damage assessment."
    )
    photo_sufficient: bool = Field(
        description="Whether this single photo is sufficient for the requested visible assessment."
    )
    insufficiency_reasons: list[str] = Field(
        default_factory=list,
        description="Reasons the photo is limited or insufficient (empty if sufficient).",
    )
    additional_views_recommended: bool = Field(
        description="Whether additional photos/angles are recommended."
    )
    recommended_views: list[str] = Field(
        default_factory=list,
        description="Concrete additional views recommended, e.g. 'close-up of front bumper'.",
    )
    vehicle_view: Literal[
        "front",
        "rear",
        "side",
        "front_three_quarter",
        "rear_three_quarter",
        "close_up",
        "other",
        "unknown",
    ] = Field(description="Coarse camera view of the vehicle, or unknown.")
    visible_parts: list[VisiblePart] = Field(
        default_factory=list,
        description="Car parts clearly visible in the photo.",
    )
    damage_present: Literal["yes", "no", "uncertain"] = Field(
        description="Image-level visible damage presence decision."
    )
    damages: list[DamageObservation] = Field(
        default_factory=list,
        description="Visible damage observations. Empty when no damage is visible or uncertain.",
    )
    artifacts: list[ArtifactNote] = Field(
        default_factory=list,
        description="Glare, reflections, shadows or other artifacts that are NOT damage.",
    )
    uncertainty_level: Literal["low", "medium", "high"] = Field(
        description="Overall subjective uncertainty category."
    )
    uncertainty_reasons: list[str] = Field(
        default_factory=list,
        description="Reasons for uncertainty (empty if low).",
    )
    limitations: list[str] = Field(
        default_factory=list,
        description="What cannot be assessed from this photo (e.g. hidden damage).",
    )
    notes: list[str] = Field(
        default_factory=list,
        description="Optional short notes; no repair cost or hidden damage estimates.",
    )

    @field_validator("schema_version", mode="before")
    @classmethod
    def _normalize_schema_version(cls, value):
        # Gemini may ignore schema "const" and emit a generic version string.
        # Normalize known equivalents without changing the JSON schema itself
        # (keeps cached responses reusable).
        if isinstance(value, str) and value.strip().lower() in {
            "p07.vision.v1",
            "1",
            "1.0",
            "1.0.0",
            "v1",
            "v1.0",
            "v1.0.0",
        }:
            return "p07.vision.v1"
        return value

    @field_validator("insufficiency_reasons", "recommended_views", "limitations", "notes")
    @classmethod
    def _strip_strings(cls, values: list[str]) -> list[str]:
        return [v.strip() for v in values if v and v.strip()]

    @model_validator(mode="after")
    def _consistent(self) -> "VisionAnalysis":
        if self.damage_present == "yes" and not self.damages:
            raise ValueError("damage_present_yes_requires_damages")
        if self.damage_present == "no" and self.damages:
            raise ValueError("damage_present_no_with_damages")
        if self.image_quality == "insufficient" and self.photo_sufficient:
            raise ValueError("insufficient_quality_cannot_be_sufficient")
        if not self.photo_sufficient and not self.insufficiency_reasons:
            raise ValueError("insufficient_photo_requires_reasons")
        if self.additional_views_recommended and not self.recommended_views:
            raise ValueError("additional_views_requires_recommended_views")
        return self


Verdict = Literal[
    "supported",
    "not_supported",
    "conflicting",
    "uncertain",
    "insufficient_evidence",
]


class CandidateVerdict(StrictModel):
    candidate_id: str = Field(
        min_length=1,
        description="Exact candidate_id copied from the request.",
    )
    verdict: Verdict = Field(
        description=(
            "supported: visible evidence matches the candidate; "
            "not_supported: visible evidence contradicts it; "
            "conflicting: evidence is mixed; "
            "uncertain: cannot decide; "
            "insufficient_evidence: photo/crop is inadequate."
        )
    )
    evidence_quality: Literal["clear", "partial", "poor", "unknown"] = Field(
        description="How clearly the relevant area is visible."
    )
    reasoning: str = Field(
        min_length=1,
        max_length=500,
        description="Short visual reasoning. No repair cost or hidden damage claims.",
    )


class VerificationResult(StrictModel):
    schema_version: Literal["p07.verify.v1"] = "p07.verify.v1"
    candidates: list[CandidateVerdict] = Field(
        default_factory=list,
        description="One verdict per requested candidate.",
    )
    photo_insufficient: bool = Field(
        description="Whether the supplied photo/crops are insufficient to verify."
    )
    additional_photos_needed: bool = Field(
        description="Whether a new photo/angle should be requested."
    )
    notes: list[str] = Field(default_factory=list)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _normalize_schema_version(cls, value):
        if isinstance(value, str) and value.strip().lower() in {
            "p07.verify.v1",
            "1",
            "1.0",
            "1.0.0",
            "v1",
            "v1.0",
            "v1.0.0",
        }:
            return "p07.verify.v1"
        return value

    @field_validator("candidates")
    @classmethod
    def _unique_candidate_ids(cls, values: list[CandidateVerdict]) -> list[CandidateVerdict]:
        ids = [v.candidate_id for v in values]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate_candidate_id")
        return values

    @field_validator("notes")
    @classmethod
    def _strip_notes(cls, values: list[str]) -> list[str]:
        return [v.strip() for v in values if v and v.strip()]


__all__ = [
    "ArtifactKind",
    "ArtifactNote",
    "CandidateVerdict",
    "Certainty",
    "DamageObservation",
    "DamageType",
    "StrictModel",
    "Verdict",
    "VerificationResult",
    "VisiblePart",
    "VisibleSeverity",
    "Visibility",
    "VisionAnalysis",
]
