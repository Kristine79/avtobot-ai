"""Experimental full CV pipeline (P0.6).

Photo Quality Gate (LangGraph workflow) -> Damage Fusion (P0.5) ->
Car Parts Segmentation -> Damage-to-Part Mapping.

The pipeline is opt-in via ``AVTOBOT_DETECTOR=cv_pipeline``. It does not
change the default detector, does not compute repair cost and never fabricates
findings, parts or mappings when a stage is unavailable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from damage_mapper import MappingConfig, MappingResult, map_damage_to_parts
from detector import DetectionResult, DetectorUnavailable
from fusion_detector import (
    FusionAnalysis,
    FusionDetector,
    default_fusion_config,
)
from parts_detector import PartsAnalysis, PartsDetector
from schemas import ModelInfo, PhotoInfo

PIPELINE_VERSION = "0.6.0"


@dataclass
class PipelineAnalysis:
    fusion_analysis: FusionAnalysis | None
    parts_analysis: PartsAnalysis | None
    mapping_result: MappingResult | None
    parts_available: bool
    warnings: list[str] = field(default_factory=list)
    stages: list[str] = field(default_factory=list)
    fusion_error: str | None = None
    parts_error: str | None = None
    latency_ms: float = 0.0


class FullCvPipelineDetector:
    name = "cv_pipeline"

    def __init__(
        self,
        *,
        fusion_detector: Any = None,
        parts_detector: Any = None,
        fusion_config: Any = None,
        mapping_config: MappingConfig | None = None,
    ) -> None:
        self.fusion = fusion_detector or FusionDetector(
            fusion_config or default_fusion_config()
        )
        self.parts_detector = parts_detector or PartsDetector()
        self.mapping_config = mapping_config or MappingConfig()

    def analyze(self, image_bytes: bytes, photo: PhotoInfo | None = None) -> PipelineAnalysis:
        t0 = time.perf_counter()
        warnings: list[str] = []
        stages: list[str] = []

        fusion_analysis: FusionAnalysis | None = None
        fusion_error: str | None = None
        try:
            fusion_analysis = self.fusion.analyze(image_bytes, photo)
            stages.append("damage_fusion")
            warnings.extend(fusion_analysis.output.warnings)
        except DetectorUnavailable as exc:
            fusion_error = str(exc)
            stages.append("damage_fusion_error")
            warnings.append(f"fusion_detector_unavailable:{fusion_error}")
        except Exception as exc:  # defensive: never fabricate findings
            fusion_error = f"{type(exc).__name__}:{exc}"
            stages.append("damage_fusion_error")
            warnings.append("fusion_detector_unavailable")

        parts_analysis: PartsAnalysis | None = None
        parts_error: str | None = None
        parts_available = False
        try:
            parts_analysis = self.parts_detector.analyze(image_bytes)
            parts_available = True
            stages.append("car_parts_segmentation")
        except DetectorUnavailable as exc:
            parts_error = str(exc)
            stages.append("car_parts_segmentation_error")
            warnings.append(f"parts_detector_unavailable:{parts_error}")
        except Exception as exc:
            parts_error = f"{type(exc).__name__}:{exc}"
            stages.append("car_parts_segmentation_error")
            warnings.append("parts_detector_unavailable")

        mapping_result: MappingResult | None = None
        if fusion_analysis is not None:
            raw_parts = parts_analysis.parts if parts_analysis is not None else None
            mapping_result = map_damage_to_parts(
                fusion_analysis.output,
                raw_parts,
                config=self.mapping_config,
                parts_available=parts_available,
            )
            stages.append("damage_to_part_mapping")
            warnings.extend(mapping_result.warnings)
        else:
            stages.append("damage_to_part_mapping_skipped")

        # Deduplicate warnings while keeping order.
        seen: set[str] = set()
        unique_warnings = []
        for w in warnings:
            if w not in seen:
                seen.add(w)
                unique_warnings.append(w)

        return PipelineAnalysis(
            fusion_analysis=fusion_analysis,
            parts_analysis=parts_analysis,
            mapping_result=mapping_result,
            parts_available=parts_available,
            warnings=unique_warnings,
            stages=stages,
            fusion_error=fusion_error,
            parts_error=parts_error,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def detect(self, photo: PhotoInfo, image_bytes: bytes) -> DetectionResult:
        analysis = self.analyze(image_bytes, photo)
        if analysis.fusion_analysis is not None:
            findings = analysis.fusion_analysis.output.findings
            status = "ok"
            strategy = analysis.fusion_analysis.strategy
            model: ModelInfo | None = ModelInfo(
                id=f"cv_pipeline:fusion:{strategy}", version=PIPELINE_VERSION
            )
        else:
            findings = None
            status = "detector_unavailable"
            model = None

        parts_out = None
        if analysis.parts_analysis is not None:
            parts_out = [p.to_dict() for p in analysis.parts_analysis.parts]

        mappings_out = None
        if analysis.mapping_result is not None:
            mappings_out = [m.to_dict() for m in analysis.mapping_result.mappings]

        return DetectionResult(
            status=status,
            findings=findings,
            repair_cost=None,
            warnings=list(analysis.warnings),
            model=model,
            parts=parts_out,
            damage_part_mappings=mappings_out,
            stages=list(analysis.stages),
        )
