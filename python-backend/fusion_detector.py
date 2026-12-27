"""Experimental computer-vision fusion engine for AvtoBot AI (P0.5).

The module combines detections from three existing ONNX artifacts:

* ``yolo11_int8``     - YOLO11m-neg detection, INT8 quantized
* ``yolo11_fp16``     - YOLO11m-neg detection, FP16 weights
* ``cardd_seg_int8``  - CarDD YOLOv8s-seg detection + instance masks

Design rules:
* Model confidence scores are NOT calibrated probabilities. Every fused score
  keeps its original per-model confidence and is explicitly marked uncalibrated.
* Every output detection keeps provenance (model key, model id, source index,
  original confidence, original bbox) and a human-readable decision reason.
* A failed/missing model degrades to partial results with a warning; absence of
  findings is never treated as proof that the vehicle is undamaged.
* Everything is deterministic for a given input set and configuration.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field, replace
from io import BytesIO
from typing import Any, Callable, Iterable, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from schemas import Finding, ModelInfo, PhotoInfo

MODEL_KEYS = ("yolo11_int8", "yolo11_fp16", "cardd_seg_int8")
MODEL_ORDER = {key: idx for idx, key in enumerate(MODEL_KEYS)}
LABELS = ["dent", "scratch", "crack", "glass_shatter", "lamp_broken", "tire_flat"]
LABEL_TO_CLASS_ID = {label: idx for idx, label in enumerate(LABELS)}
DAMAGE_TYPE_BY_LABEL = {
    "dent": "dent",
    "scratch": "scratch",
    "crack": "crack",
    "glass_shatter": "glass",
    "lamp_broken": "lamp",
    "tire_flat": "tyre",
}

FUSION_VERSION = "0.5.0"

# Default per-model thresholds replicate the already validated detector floors.
# These are operating thresholds, not calibrated probabilities.
BASE_THRESHOLDS: dict[str, dict[str, float]] = {
    "yolo11_int8": {
        **{label: 0.10 for label in LABELS},
        "lamp_broken": 0.60,
        "tire_flat": 0.60,
    },
    "yolo11_fp16": {
        **{label: 0.10 for label in LABELS},
        "lamp_broken": 0.60,
        "tire_flat": 0.60,
    },
    "cardd_seg_int8": {
        **{label: 0.25 for label in LABELS},
        "lamp_broken": 0.60,
        "tire_flat": 0.60,
    },
}

# Equal-weight prior used where no class-specific weighting is requested.
EQUAL_WEIGHTS: dict[str, dict[str, float]] = {
    key: {label: 1.0 for label in LABELS} for key in MODEL_KEYS
}

# Hand-set, explicitly uncalibrated per-class priors used by strategy C.
# They are small prior adjustments (not fitted probabilities) and are kept
# separate so they can be revised from a development split only.
STRATEGY_C_WEIGHTS: dict[str, dict[str, float]] = {
    "yolo11_int8": {label: 1.0 for label in LABELS},
    "yolo11_fp16": {
        "dent": 0.8,
        "scratch": 0.8,
        "crack": 1.0,
        "glass_shatter": 0.9,
        "lamp_broken": 0.7,
        "tire_flat": 0.8,
    },
}

# Per-class weights for all-model fusion (strategy D / E / F defaults).
ALL_MODEL_WEIGHTS: dict[str, dict[str, float]] = {
    "yolo11_int8": {label: 1.0 for label in LABELS},
    "yolo11_fp16": {
        "dent": 1.0,
        "scratch": 0.9,
        "crack": 1.0,
        "glass_shatter": 1.0,
        "lamp_broken": 0.8,
        "tire_flat": 1.0,
    },
    "cardd_seg_int8": {
        "dent": 1.1,
        "scratch": 0.9,
        "crack": 1.0,
        "glass_shatter": 1.0,
        "lamp_broken": 0.7,
        "tire_flat": 1.0,
    },
}

# Fallback model metadata when a detector object is injected in tests.
MODEL_META = {
    "yolo11_int8": (
        "sosa123454321/cekicin-damage-yolo11m-neg-onnx",
        "ee27c2556a5c873ce2ff959eb7e491bad60c23a8/model_quant.onnx",
    ),
    "yolo11_fp16": (
        "sosa123454321/cekicin-damage-yolo11m-neg-onnx",
        "ee27c2556a5c873ce2ff959eb7e491bad60c23a8/model_fp16w.onnx",
    ),
    "cardd_seg_int8": (
        "sosa123454321/cekicin-cardd-yolov8s-seg-onnx",
        "e1d63c46f21c8d92b8a21d7860a5fbbaf0f1e195/model_quant.onnx",
    ),
}


@dataclass
class Detection:
    """One raw detection as returned by a single model (original coords)."""

    model: str
    model_id: str
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]
    class_id: int | None = None
    model_version: str | None = None
    mask: np.ndarray | None = None  # bool (H, W), optional instance mask
    source_index: int = 0

    @property
    def resolved_class_id(self) -> int:
        if self.class_id is not None:
            return int(self.class_id)
        return LABEL_TO_CLASS_ID.get(self.label, 0)

    @property
    def damage_type(self) -> str:
        return DAMAGE_TYPE_BY_LABEL.get(self.label, self.label)


@dataclass(frozen=True)
class SourceRecord:
    """Serializable provenance record for one contributing model detection."""

    model: str
    model_id: str
    model_version: str | None
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]
    source_index: int
    has_mask: bool = False
    mask_area: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "label": self.label,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
            "source_index": self.source_index,
            "has_mask": self.has_mask,
            "mask_area": self.mask_area,
        }


@dataclass
class RejectedDetection:
    detection: Detection
    reason: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.detection.model,
            "model_id": self.detection.model_id,
            "label": self.detection.label,
            "confidence": self.detection.confidence,
            "bbox": list(self.detection.bbox),
            "source_index": self.detection.source_index,
            "reason": self.reason,
            "detail": self.detail,
        }


@dataclass
class FusedDetection:
    """Merged damage candidate with full provenance and decision metadata."""

    label: str
    class_id: int
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    sources: list[Detection]
    supporting_models: list[str]
    status: Literal["accepted", "ambiguous"]
    reasons: list[str]
    algorithm: str = "cluster"
    mask: np.ndarray | None = None
    weighted_mean_confidence: float | None = None
    is_calibrated_probability: bool = False

    @property
    def damage_type(self) -> str:
        return DAMAGE_TYPE_BY_LABEL.get(self.label, self.label)

    def to_finding(self) -> Finding:
        return Finding(
            class_id=int(self.class_id),
            label=self.label,
            damage_type=self.damage_type,
            confidence=round(float(np.clip(self.confidence, 0.0, 1.0)), 6),
            bbox_xyxy=[round(float(v), 2) for v in self.bbox_xyxy],
        )

    def to_dict(self, include_sources: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "label": self.label,
            "class_id": self.class_id,
            "damage_type": self.damage_type,
            "confidence": round(float(self.confidence), 6),
            "weighted_mean_confidence": (
                None
                if self.weighted_mean_confidence is None
                else round(float(self.weighted_mean_confidence), 6)
            ),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "supporting_models": list(self.supporting_models),
            "support_count": len(self.supporting_models),
            "status": self.status,
            "needs_review": self.status == "ambiguous",
            "reasons": list(self.reasons),
            "algorithm": self.algorithm,
            "has_mask": self.mask is not None,
            "mask_area": int(self.mask.sum()) if self.mask is not None else None,
            "is_calibrated_probability": False,
        }
        if include_sources:
            out["sources"] = [
                SourceRecord(
                    model=s.model,
                    model_id=s.model_id,
                    model_version=s.model_version,
                    label=s.label,
                    confidence=s.confidence,
                    bbox=s.bbox,
                    source_index=s.source_index,
                    has_mask=s.mask is not None,
                    mask_area=int(s.mask.sum()) if s.mask is not None else None,
                ).to_dict()
                for s in self.sources
            ]
        return out


@dataclass
class FusionOutput:
    fused: list[FusedDetection]
    rejected: list[RejectedDetection]
    warnings: list[str]
    model_status: dict[str, str]
    called_models: list[str]
    strategy: str
    is_calibrated_probability: bool = False

    @property
    def findings(self) -> list[Finding]:
        return [item.to_finding() for item in self.fused]

    @property
    def review_queue(self) -> list[FusedDetection]:
        return [item for item in self.fused if item.status == "ambiguous"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "is_calibrated_probability": False,
            "model_status": dict(self.model_status),
            "called_models": list(self.called_models),
            "warnings": list(self.warnings),
            "fused": [item.to_dict() for item in self.fused],
            "rejected": [item.to_dict() for item in self.rejected],
        }


@dataclass(frozen=True)
class FusionConfig:
    strategy: str = "D"
    active_models: tuple[str, ...] = MODEL_KEYS
    algorithm: Literal["cluster", "wbf"] = "cluster"
    model_weights: dict[str, dict[str, float]] = field(
        default_factory=lambda: _copy_weights(ALL_MODEL_WEIGHTS)
    )
    confidence_thresholds: dict[str, dict[str, float]] = field(
        default_factory=lambda: _copy_thresholds(BASE_THRESHOLDS)
    )
    # Spatial association: boxes via IoU; masks via mask IoU or mask-in-box.
    iou_match_threshold: float = 0.45
    mask_iou_threshold: float = 0.30
    mask_box_overlap_threshold: float = 0.50
    conflict_iou_threshold: float = 0.35
    dedup_iou_threshold: float = 0.55
    fusion_score_threshold: float = 0.15
    agreement_bonus: float = 0.10
    single_model_factor: float = 1.0
    require_confirmation: bool = False
    min_models_confirm: int = 2
    unconfirmed_action: Literal["accept", "ambiguous", "reject"] = "ambiguous"
    flag_single_model: bool = False
    ambiguity_low: float = 0.15
    ambiguity_high: float = 0.35
    conflict_margin: float = 0.85
    # Weighted Boxes Fusion parameters (strategy F).
    wbf_iou_threshold: float = 0.55
    # Cascade inference parameters (strategy E).
    cascade_trigger_confidence: float = 0.45
    cascade_secondary_models: tuple[str, ...] = ("yolo11_fp16", "cardd_seg_int8")

    def weight(self, model: str, label: str) -> float:
        return float(self.model_weights.get(model, {}).get(label, 1.0))

    def threshold(self, model: str, label: str) -> float:
        model_cfg = self.confidence_thresholds.get(model, {})
        return float(model_cfg.get(label, model_cfg.get("*", 0.0)))


def _copy_weights(src: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {k: dict(v) for k, v in src.items()}


def _copy_thresholds(src: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {k: dict(v) for k, v in src.items()}


def strategy_config(
    strategy: str = "D",
    *,
    weights: dict[str, dict[str, float]] | None = None,
    thresholds: dict[str, dict[str, float]] | None = None,
    **overrides: Any,
) -> FusionConfig:
    """Build a reproducible preset for experimental strategies A-F."""
    key = str(strategy).upper()
    base_weights = _copy_weights(EQUAL_WEIGHTS)
    model_thresholds = _copy_thresholds(BASE_THRESHOLDS)

    if key == "A":
        params: dict[str, Any] = dict(
            strategy="A",
            active_models=("yolo11_int8",),
            algorithm="cluster",
            model_weights=base_weights,
            require_confirmation=False,
            unconfirmed_action="ambiguous",
            flag_single_model=True,
            fusion_score_threshold=0.0,
            ambiguity_low=0.10,
            ambiguity_high=0.25,
        )
    elif key == "B":
        # Confirmation strategy: keep INT8 detections only when CarDD confirms
        # the same class at the same location.
        params = dict(
            strategy="B",
            active_models=("yolo11_int8", "cardd_seg_int8"),
            algorithm="cluster",
            model_weights=base_weights,
            require_confirmation=True,
            min_models_confirm=2,
            unconfirmed_action="reject",
            flag_single_model=False,
            fusion_score_threshold=0.15,
            ambiguity_low=0.15,
            ambiguity_high=0.30,
            agreement_bonus=0.10,
        )
    elif key == "C":
        params = dict(
            strategy="C",
            active_models=("yolo11_int8", "yolo11_fp16"),
            algorithm="cluster",
            model_weights=_copy_weights(STRATEGY_C_WEIGHTS),
            require_confirmation=False,
            unconfirmed_action="ambiguous",
            flag_single_model=True,
            fusion_score_threshold=0.15,
            ambiguity_low=0.15,
            ambiguity_high=0.35,
        )
    elif key == "D":
        params = dict(
            strategy="D",
            active_models=MODEL_KEYS,
            algorithm="cluster",
            model_weights=_copy_weights(ALL_MODEL_WEIGHTS),
            require_confirmation=False,
            unconfirmed_action="ambiguous",
            flag_single_model=True,
            fusion_score_threshold=0.15,
            ambiguity_low=0.15,
            ambiguity_high=0.35,
        )
    elif key == "E":
        params = dict(
            strategy="E",
            active_models=MODEL_KEYS,
            algorithm="cluster",
            model_weights=_copy_weights(ALL_MODEL_WEIGHTS),
            require_confirmation=False,
            unconfirmed_action="ambiguous",
            flag_single_model=True,
            fusion_score_threshold=0.15,
            ambiguity_low=0.15,
            ambiguity_high=0.35,
            cascade_trigger_confidence=0.45,
        )
    elif key == "F":
        params = dict(
            strategy="F",
            active_models=MODEL_KEYS,
            algorithm="wbf",
            model_weights=_copy_weights(ALL_MODEL_WEIGHTS),
            require_confirmation=False,
            unconfirmed_action="accept",
            flag_single_model=True,
            fusion_score_threshold=0.10,
            ambiguity_low=0.10,
            ambiguity_high=0.25,
            wbf_iou_threshold=0.55,
            conflict_iou_threshold=0.35,
        )
    else:
        raise ValueError(f"unknown_fusion_strategy:{strategy}")

    if weights is not None:
        params["model_weights"] = _copy_weights(weights)
    if thresholds is not None:
        params["confidence_thresholds"] = _copy_thresholds(thresholds)
    params.update(overrides)
    return FusionConfig(**params)


def default_fusion_config() -> FusionConfig:
    # P0.6: strategy C (INT8 + FP16w) is the recommended experimental default.
    # Its advantage over A is preliminary (small independent holdout), not
    # proven on a large dataset; all other strategies remain selectable via env.
    strategy = os.getenv("AVTOBOT_FUSION_STRATEGY", "C").upper()
    if strategy not in {"A", "B", "C", "D", "E", "F"}:
        strategy = "C"
    return strategy_config(strategy)


# ---------------------------------------------------------------------------
# Geometry and spatial association
# ---------------------------------------------------------------------------


def box_area(box: tuple[float, float, float, float] | np.ndarray) -> float:
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def box_iou(
    a: tuple[float, float, float, float] | np.ndarray,
    b: tuple[float, float, float, float] | np.ndarray,
) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    ma = a.astype(bool)
    mb = b.astype(bool)
    inter = int(np.logical_and(ma, mb).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(ma, mb).sum())
    return inter / union if union > 0 else 0.0


def mask_in_box_ratio(mask: np.ndarray, box: tuple[float, float, float, float]) -> float:
    """Fraction of a segmentation mask that lies inside a bounding box."""
    m = mask.astype(bool)
    area = int(m.sum())
    if area == 0:
        return 0.0
    h, w = m.shape[:2]
    x1 = int(max(0, math.floor(box[0])))
    y1 = int(max(0, math.floor(box[1])))
    x2 = int(min(w, math.ceil(box[2])))
    y2 = int(min(h, math.ceil(box[3])))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inside = int(m[y1:y2, x1:x2].sum())
    return inside / area


def spatial_match(a: Detection, b: Detection, cfg: FusionConfig) -> tuple[bool, float, str]:
    """Decide whether two detections describe the same spatial damage.

    Returns (matched, score, basis). Masks are preferred when both detections
    have compatible masks; a CarDD mask against another model's bbox uses
    mask-in-box coverage.
    """
    if (
        a.mask is not None
        and b.mask is not None
        and a.mask.shape == b.mask.shape
    ):
        score = mask_iou(a.mask, b.mask)
        return score >= cfg.mask_iou_threshold, score, "mask_iou"
    if a.mask is not None and b.mask is None:
        score = mask_in_box_ratio(a.mask, b.bbox)
        return score >= cfg.mask_box_overlap_threshold, score, "mask_in_box"
    if b.mask is not None and a.mask is None:
        score = mask_in_box_ratio(b.mask, a.bbox)
        return score >= cfg.mask_box_overlap_threshold, score, "mask_in_box"
    score = box_iou(a.bbox, b.bbox)
    return score >= cfg.iou_match_threshold, score, "box_iou"


def _candidate_overlap(
    bbox_a: tuple[float, float, float, float],
    mask_a: np.ndarray | None,
    bbox_b: tuple[float, float, float, float],
    mask_b: np.ndarray | None,
    threshold: float,
) -> float:
    if mask_a is not None and mask_b is not None and mask_a.shape == mask_b.shape:
        return mask_iou(mask_a, mask_b)
    if mask_a is not None:
        return mask_in_box_ratio(mask_a, bbox_b)
    if mask_b is not None:
        return mask_in_box_ratio(mask_b, bbox_a)
    return box_iou(bbox_a, bbox_b)


# ---------------------------------------------------------------------------
# Fusion engine
# ---------------------------------------------------------------------------


@dataclass
class _Candidate:
    label: str
    detections: list[Detection]
    confidence: float
    weighted_mean_confidence: float
    bbox: tuple[float, float, float, float]
    mask: np.ndarray | None
    supporting_models: list[str]
    reasons: list[str]
    algorithm: str
    status: Literal["accepted", "ambiguous"] = "accepted"
    rejected_reason: str | None = None

    @property
    def support(self) -> int:
        return len(self.supporting_models)


def _sort_detections(detections: Iterable[Detection]) -> list[Detection]:
    return sorted(
        detections,
        key=lambda d: (
            -float(d.confidence),
            MODEL_ORDER.get(d.model, 99),
            d.model,
            d.source_index,
            float(d.bbox[0]),
            float(d.bbox[1]),
            float(d.bbox[2]),
            float(d.bbox[3]),
            d.label,
        ),
    )


def _weighted_box(detections: list[Detection], cfg: FusionConfig) -> tuple[float, float, float, float]:
    num = np.zeros(4, dtype=np.float64)
    den = 0.0
    for d in detections:
        w = cfg.weight(d.model, d.label) * max(float(d.confidence), 1e-9)
        num += w * np.asarray(d.bbox, dtype=np.float64)
        den += w
    if den <= 0:
        return detections[0].bbox
    vals = num / den
    return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))


def _union_mask(detections: list[Detection]) -> np.ndarray | None:
    masks = [d.mask for d in detections if d.mask is not None]
    if not masks:
        return None
    first = masks[0]
    if any(m.shape != first.shape for m in masks[1:]):
        # Incompatible mask shapes: keep the highest-confidence mask only.
        return np.asarray(first, dtype=bool)
    result = np.zeros(first.shape, dtype=bool)
    for m in masks:
        result |= np.asarray(m, dtype=bool)
    return result


def _cluster_key(c: _Candidate) -> str:
    return f"{c.label}|{','.join(c.supporting_models)}|{c.bbox[0]:.2f},{c.bbox[1]:.2f}"


class FusionEngine:
    """Pure, deterministic fusion logic (no model inference inside)."""

    def fuse(
        self,
        detections_by_model: dict[str, list[Detection] | None],
        cfg: FusionConfig,
        *,
        model_status: dict[str, str] | None = None,
        called_models: list[str] | None = None,
    ) -> FusionOutput:
        status = {
            key: ("ok" if detections_by_model.get(key) is not None else "unavailable")
            for key in MODEL_KEYS
        }
        if model_status:
            status.update(model_status)

        rejected: list[RejectedDetection] = []
        warnings: list[str] = ["fusion_scores_are_not_calibrated_probabilities"]

        # 1. Per-model/class threshold filtering.
        filtered_by_label: dict[str, list[Detection]] = {label: [] for label in LABELS}
        for model in cfg.active_models:
            raw = detections_by_model.get(model)
            if raw is None:
                continue
            for det in _sort_detections(raw):
                if det.label not in filtered_by_label:
                    filtered_by_label[det.label] = []
                threshold = cfg.threshold(det.model, det.label)
                if det.confidence < threshold:
                    rejected.append(
                        RejectedDetection(
                            det,
                            "below_model_class_threshold",
                            f"confidence={det.confidence:.4f}<{threshold:.4f}",
                        )
                    )
                    continue
                filtered_by_label[det.label].append(det)

        # 2. Build same-class spatial candidates.
        candidates: list[_Candidate] = []
        for label, dets in sorted(filtered_by_label.items()):
            if not dets:
                continue
            if cfg.algorithm == "wbf":
                candidates.extend(self._build_wbf_candidates(label, dets, cfg))
            else:
                candidates.extend(self._build_cluster_candidates(label, dets, cfg))

        # 2b. Drop duplicate detections from the same model inside a cluster.
        self._prune_same_model_duplicates(candidates, cfg, rejected)

        # 3. Deduplicate candidates of the same label that still overlap.
        candidates = self._deduplicate_candidates(candidates, cfg, rejected)

        # 4. Resolve conflicting classes at spatially overlapping locations.
        final_candidates = self._resolve_class_conflicts(candidates, cfg, rejected)

        # 5. Apply confirmation policy, score threshold and ambiguity marking.
        fused: list[FusedDetection] = []
        for cand in final_candidates:
            if cand.rejected_reason:
                for det in cand.detections:
                    rejected.append(
                        RejectedDetection(det, cand.rejected_reason, ";".join(cand.reasons))
                    )
                continue

            if cand.support < cfg.min_models_confirm and cfg.require_confirmation:
                if cfg.unconfirmed_action == "reject":
                    for det in cand.detections:
                        rejected.append(
                            RejectedDetection(
                                det,
                                "unconfirmed_by_multiple_models",
                                f"support={cand.support}<{cfg.min_models_confirm}",
                            )
                        )
                    continue
                if cfg.unconfirmed_action == "ambiguous":
                    cand.status = "ambiguous"
                    cand.reasons.append("unconfirmed_single_model")
                else:
                    cand.reasons.append("single_model_accepted")

            if cand.confidence < cfg.fusion_score_threshold:
                for det in cand.detections:
                    rejected.append(
                        RejectedDetection(
                            det,
                            "below_fusion_score_threshold",
                            f"score={cand.confidence:.4f}<{cfg.fusion_score_threshold:.4f}",
                        )
                    )
                continue

            if cfg.flag_single_model and cand.support == 1:
                cand.status = "ambiguous"
                cand.reasons.append("single_model_support")
            if cfg.ambiguity_low <= cand.confidence < cfg.ambiguity_high:
                cand.status = "ambiguous"
                cand.reasons.append(
                    f"low_confidence_band:{cfg.ambiguity_low:.2f}-{cfg.ambiguity_high:.2f}"
                )
            if cand.support >= 2:
                cand.reasons.append(f"confirmed_by_models:{'+'.join(cand.supporting_models)}")
            else:
                cand.reasons.append(f"single_model:{cand.supporting_models[0]}")

            fused.append(
                FusedDetection(
                    label=cand.label,
                    class_id=LABEL_TO_CLASS_ID.get(cand.label, 0),
                    confidence=cand.confidence,
                    bbox_xyxy=cand.bbox,
                    sources=sorted(
                        cand.detections,
                        key=lambda d: (MODEL_ORDER.get(d.model, 99), d.source_index),
                    ),
                    supporting_models=list(cand.supporting_models),
                    status=cand.status,
                    reasons=list(cand.reasons),
                    algorithm=cand.algorithm,
                    mask=cand.mask,
                    weighted_mean_confidence=cand.weighted_mean_confidence,
                )
            )

        fused.sort(
            key=lambda f: (
                -f.confidence,
                f.label,
                f.bbox_xyxy[0],
                f.bbox_xyxy[1],
                f.bbox_xyxy[2],
                f.bbox_xyxy[3],
            )
        )
        rejected.sort(
            key=lambda r: (
                r.reason,
                r.detection.model,
                r.detection.label,
                -r.detection.confidence,
                r.detection.source_index,
            )
        )

        ambiguous_n = sum(1 for f in fused if f.status == "ambiguous")
        if ambiguous_n:
            warnings.append(f"ambiguous_findings_need_review:{ambiguous_n}")
        if not fused:
            warnings.append("absence_of_findings_is_not_proof_of_no_damage")
        for model, state in sorted(status.items()):
            if state not in ("ok", "not_run") and model in cfg.active_models:
                warnings.append(f"partial_results_model_unavailable:{model}:{state}")
        if called_models is not None:
            for model in called_models:
                state = status.get(model, "unavailable")
                if state not in ("ok", "not_run"):
                    warning = f"partial_results_model_unavailable:{model}:{state}"
                    if warning not in warnings:
                        warnings.append(warning)

        return FusionOutput(
            fused=fused,
            rejected=rejected,
            warnings=warnings,
            model_status=status,
            called_models=list(called_models if called_models is not None else cfg.active_models),
            strategy=cfg.strategy,
            is_calibrated_probability=False,
        )

    def _score_detections(
        self, detections: list[Detection], cfg: FusionConfig
    ) -> tuple[float, float, list[str]]:
        weights = [cfg.weight(d.model, d.label) for d in detections]
        total_w = sum(weights)
        if total_w <= 0:
            weighted_mean = float(np.mean([d.confidence for d in detections]))
        else:
            weighted_mean = sum(
                w * d.confidence for w, d in zip(weights, detections)
            ) / total_w
        support = len({d.model for d in detections})
        score = weighted_mean * (1.0 + cfg.agreement_bonus * (support - 1))
        if support == 1:
            score *= cfg.single_model_factor
        score = float(min(1.0, max(0.0, score)))
        reasons = [
            f"weighted_mean_conf:{weighted_mean:.4f}",
            f"support:{support}",
            f"agreement_bonus:{cfg.agreement_bonus:.2f}",
        ]
        return score, weighted_mean, reasons

    def _build_cluster_candidates(
        self, label: str, detections: list[Detection], cfg: FusionConfig
    ) -> list[_Candidate]:
        clusters: list[list[Detection]] = []
        cluster_bases: list[str] = []
        for det in detections:
            best_idx = -1
            best_score = -1.0
            best_basis = ""
            for idx, members in enumerate(clusters):
                # Compare with any member so non-transitive boxes still merge.
                for member in members:
                    matched, score, basis = spatial_match(det, member, cfg)
                    if matched and score > best_score:
                        best_idx = idx
                        best_score = score
                        best_basis = basis
            if best_idx >= 0:
                clusters[best_idx].append(det)
                cluster_bases[best_idx] = best_basis
            else:
                clusters.append([det])
                cluster_bases.append("new")

        out: list[_Candidate] = []
        for members, basis in zip(clusters, cluster_bases):
            members = _sort_detections(members)
            score, weighted_mean, reasons = self._score_detections(members, cfg)
            reasons = [*reasons, f"spatial_basis:{basis}"]
            models = sorted(
                {d.model for d in members}, key=lambda m: MODEL_ORDER.get(m, 99)
            )
            out.append(
                _Candidate(
                    label=label,
                    detections=members,
                    confidence=score,
                    weighted_mean_confidence=weighted_mean,
                    bbox=_weighted_box(members, cfg),
                    mask=_union_mask(members),
                    supporting_models=models,
                    reasons=reasons,
                    algorithm="cluster",
                )
            )
        return out

    def _build_wbf_candidates(
        self, label: str, detections: list[Detection], cfg: FusionConfig
    ) -> list[_Candidate]:
        """Weighted Boxes Fusion (Solovyev-style) with class weights.

        Box coordinates are weighted by ``model_weight * confidence``.
        Confidence is ``weighted_mean_conf * min(support, total_models) /
        total_models``, so a single-model box is penalized by model support.
        """
        clusters: list[dict[str, Any]] = []
        total_models = max(1, len(cfg.active_models))
        for det in detections:
            best_idx = -1
            best_iou = 0.0
            for idx, cluster in enumerate(clusters):
                if cluster["label"] != label:
                    continue
                overlap = box_iou(det.bbox, cluster["bbox"])
                if overlap >= cfg.wbf_iou_threshold and overlap > best_iou:
                    best_iou = overlap
                    best_idx = idx
            if best_idx >= 0:
                clusters[best_idx]["members"].append(det)
                members = clusters[best_idx]["members"]
                clusters[best_idx]["bbox"] = _weighted_box(members, cfg)
            else:
                clusters.append({"label": label, "members": [det], "bbox": det.bbox})

        out: list[_Candidate] = []
        for cluster in clusters:
            members = _sort_detections(cluster["members"])
            weights = [cfg.weight(d.model, d.label) for d in members]
            total_w = sum(weights) or 1.0
            weighted_mean = sum(
                w * d.confidence for w, d in zip(weights, members)
            ) / total_w
            support = len({d.model for d in members})
            factor = min(support, total_models) / total_models
            score = float(min(1.0, max(0.0, weighted_mean * factor)))
            models = sorted(
                {d.model for d in members}, key=lambda m: MODEL_ORDER.get(m, 99)
            )
            reasons = [
                f"wbf_weighted_mean_conf:{weighted_mean:.4f}",
                f"wbf_support_factor:{support}/{total_models}",
                f"spatial_basis:wbf_iou>={cfg.wbf_iou_threshold:.2f}",
            ]
            out.append(
                _Candidate(
                    label=label,
                    detections=members,
                    confidence=score,
                    weighted_mean_confidence=weighted_mean,
                    bbox=tuple(float(v) for v in cluster["bbox"]),
                    mask=_union_mask(members),
                    supporting_models=models,
                    reasons=reasons,
                    algorithm="wbf",
                )
            )
        return out

    def _prune_same_model_duplicates(
        self,
        candidates: list[_Candidate],
        cfg: FusionConfig,
        rejected: list[RejectedDetection],
    ) -> None:
        for cand in candidates:
            cand.detections = _sort_detections(cand.detections)
            seen: set[str] = set()
            kept: list[Detection] = []
            changed = False
            for det in cand.detections:
                if det.model in seen:
                    changed = True
                    rejected.append(
                        RejectedDetection(
                            det,
                            "duplicate_within_model_or_cluster",
                            f"duplicate_of:{det.model}",
                        )
                    )
                    continue
                seen.add(det.model)
                kept.append(det)
            if not changed:
                continue
            cand.detections = _sort_detections(kept)
            score, wmean, reasons = self._score_detections(cand.detections, cfg)
            cand.confidence = score
            cand.weighted_mean_confidence = wmean
            cand.bbox = _weighted_box(cand.detections, cfg)
            cand.mask = _union_mask(cand.detections)
            cand.supporting_models = sorted(
                {d.model for d in cand.detections},
                key=lambda m: MODEL_ORDER.get(m, 99),
            )
            cand.reasons = [*cand.reasons, *reasons]

    def _deduplicate_candidates(
        self,
        candidates: list[_Candidate],
        cfg: FusionConfig,
        rejected: list[RejectedDetection],
    ) -> list[_Candidate]:
        ordered = sorted(
            candidates,
            key=lambda c: (
                -c.confidence,
                c.label,
                c.bbox[0],
                c.bbox[1],
                c.bbox[2],
                c.bbox[3],
                ",".join(c.supporting_models),
            ),
        )
        kept: list[_Candidate] = []
        for cand in ordered:
            duplicate_of: _Candidate | None = None
            for existing in kept:
                if existing.label != cand.label:
                    continue
                overlap = _candidate_overlap(
                    cand.bbox, cand.mask, existing.bbox, existing.mask,
                    cfg.dedup_iou_threshold,
                )
                if overlap >= cfg.dedup_iou_threshold:
                    duplicate_of = existing
                    break
            if duplicate_of is not None:
                existing_models = set(duplicate_of.supporting_models)
                for det in cand.detections:
                    # Same-model duplicates are dropped; new model evidence is
                    # merged into the surviving cluster to preserve provenance.
                    if det.model not in existing_models:
                        duplicate_of.detections.append(det)
                        existing_models.add(det.model)
                    else:
                        rejected.append(
                            RejectedDetection(
                                det,
                                "duplicate_within_model_or_cluster",
                                f"duplicate_of:{duplicate_of.label}",
                            )
                        )
                duplicate_of.detections = _sort_detections(duplicate_of.detections)
                score, wmean, reasons = self._score_detections(
                    duplicate_of.detections, cfg
                )
                duplicate_of.confidence = score
                duplicate_of.weighted_mean_confidence = wmean
                duplicate_of.bbox = _weighted_box(duplicate_of.detections, cfg)
                duplicate_of.mask = _union_mask(duplicate_of.detections)
                duplicate_of.supporting_models = sorted(
                    {d.model for d in duplicate_of.detections},
                    key=lambda m: MODEL_ORDER.get(m, 99),
                )
                duplicate_of.reasons = [*duplicate_of.reasons, *reasons]
            else:
                kept.append(cand)
        return kept

    def _resolve_class_conflicts(
        self,
        candidates: list[_Candidate],
        cfg: FusionConfig,
        rejected: list[RejectedDetection],
    ) -> list[_Candidate]:
        n = len(candidates)
        if n <= 1:
            return candidates

        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        for i in range(n):
            for j in range(i + 1, n):
                if candidates[i].label == candidates[j].label:
                    continue
                overlap = _candidate_overlap(
                    candidates[i].bbox,
                    candidates[i].mask,
                    candidates[j].bbox,
                    candidates[j].mask,
                    cfg.conflict_iou_threshold,
                )
                if overlap >= cfg.conflict_iou_threshold:
                    union(i, j)

        groups: dict[int, list[int]] = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(i)

        for indices in groups.values():
            if len(indices) == 1:
                continue
            group = [candidates[i] for i in indices]
            group.sort(
                key=lambda c: (
                    -c.confidence,
                    c.label,
                    c.bbox[0],
                    c.bbox[1],
                    c.bbox[2],
                    c.bbox[3],
                )
            )
            winner = group[0]
            second = group[1]
            winner.reasons.append(
                f"conflict_resolved:{winner.label}|{winner.confidence:.3f}"
                f">={second.label}|{second.confidence:.3f}"
            )
            if (
                winner.confidence > 0
                and second.confidence / winner.confidence >= cfg.conflict_margin
            ):
                winner.status = "ambiguous"
                winner.reasons.append(
                    f"close_class_conflict:{second.label}:{second.confidence:.3f}"
                )
            for loser in group[1:]:
                loser.rejected_reason = f"conflicting_class_lost_to:{winner.label}"
                loser.reasons.append(
                    f"conflict_with:{winner.label}:{winner.confidence:.3f}"
                )
        return candidates


# ---------------------------------------------------------------------------
# Detector wrapper with real ONNX models, selective cascade and robustness
# ---------------------------------------------------------------------------


@dataclass
class FusionAnalysis:
    output: FusionOutput
    strategy: str
    called_models: list[str]
    model_timings_ms: dict[str, float]
    latency_ms: float
    used_fallback: bool = False


def _detection_from_finding(
    model: str,
    model_id: str,
    model_version: str | None,
    finding: Finding,
    source_index: int,
    mask: np.ndarray | None = None,
) -> Detection:
    return Detection(
        model=model,
        model_id=model_id,
        model_version=model_version,
        label=finding.label,
        class_id=finding.class_id,
        confidence=float(finding.confidence),
        bbox=(
            float(finding.bbox_xyxy[0]),
            float(finding.bbox_xyxy[1]),
            float(finding.bbox_xyxy[2]),
            float(finding.bbox_xyxy[3]),
        ),
        mask=mask,
        source_index=source_index,
    )


class FusionDetector:
    """API-compatible detector with ``AVTOBOT_DETECTOR=fusion``."""

    name = "fusion"

    def __init__(
        self,
        config: FusionConfig | None = None,
        *,
        models: dict[str, Any] | None = None,
    ) -> None:
        self.config = config or default_fusion_config()
        self._injected_models = dict(models) if models is not None else None
        self._models: dict[str, Any] = {}

    def _get_model(self, key: str) -> Any:
        if self._injected_models is not None:
            if key not in self._injected_models:
                raise KeyError(key)
            return self._injected_models[key]
        if key in self._models:
            return self._models[key]
        if key == "yolo11_int8":
            from model_registry import DAMAGE_MODEL_INT8_CONFIG
            from yolo_damage_detector import YoloDamageDetector

            self._models[key] = YoloDamageDetector(DAMAGE_MODEL_INT8_CONFIG)
        elif key == "yolo11_fp16":
            from model_registry import DAMAGE_MODEL_FP16_CONFIG
            from yolo_damage_detector import YoloDamageDetector

            self._models[key] = YoloDamageDetector(DAMAGE_MODEL_FP16_CONFIG)
        elif key == "cardd_seg_int8":
            from model_registry import CARDDS_SEG_INT8_CONFIG
            from segmentation_detector import YoloSegDetector

            self._models[key] = YoloSegDetector(CARDDS_SEG_INT8_CONFIG)
        else:
            raise KeyError(key)
        return self._models[key]

    def _model_meta(self, key: str, model: Any) -> tuple[str, str | None]:
        cfg = getattr(model, "config", None)
        if cfg is not None:
            return str(getattr(cfg, "model_id", MODEL_META[key][0])), getattr(
                cfg, "version", MODEL_META[key][1]
            )
        return MODEL_META[key]

    def _run_model(
        self, key: str, image_bytes: bytes, photo: PhotoInfo | None
    ) -> tuple[list[Detection] | None, float, str | None]:
        from detector import DetectorUnavailable

        t0 = time.perf_counter()
        try:
            model = self._get_model(key)
            model_id, model_version = self._model_meta(key, model)
            if key == "cardd_seg_int8":
                if hasattr(model, "analyze"):
                    analysis = model.analyze(image_bytes)
                    segments = analysis.segments
                    dets = [
                        _detection_from_finding(
                            key,
                            model_id,
                            model_version,
                            seg.finding,
                            idx,
                            mask=seg.mask,
                        )
                        for idx, seg in enumerate(segments)
                    ]
                elif hasattr(model, "detect_segments"):
                    segments = model.detect_segments(image_bytes)
                    dets = [
                        _detection_from_finding(
                            key,
                            model_id,
                            model_version,
                            seg.finding,
                            idx,
                            mask=seg.mask,
                        )
                        for idx, seg in enumerate(segments)
                    ]
                else:
                    result = model.detect(photo, image_bytes)
                    dets = self._detections_from_result(key, model_id, model_version, result)
            else:
                result = model.detect(photo, image_bytes)
                dets = self._detections_from_result(key, model_id, model_version, result)
            elapsed = (time.perf_counter() - t0) * 1000.0
            return dets, elapsed, None
        except DetectorUnavailable as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return None, elapsed, str(exc)
        except KeyError:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return None, elapsed, "model_not_configured"
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return None, elapsed, f"{type(exc).__name__}:{exc}"

    def _detections_from_result(
        self, key: str, model_id: str, model_version: str | None, result: Any
    ) -> list[Detection]:
        from detector import DetectorUnavailable

        status = getattr(result, "status", "ok")
        findings = getattr(result, "findings", None)
        if status != "ok" or findings is None:
            warnings = getattr(result, "warnings", [])
            raise DetectorUnavailable(
                warnings[0] if warnings else f"model_status_{status}"
            )
        return [
            _detection_from_finding(key, model_id, model_version, f, idx)
            for idx, f in enumerate(findings)
        ]

    def _cascade_needs_secondary(self, detections: list[Detection]) -> tuple[bool, list[str]]:
        cfg = self.config
        if not detections:
            return True, ["no_primary_detections"]
        triggers: list[str] = []
        for det in detections:
            if det.confidence < cfg.cascade_trigger_confidence:
                triggers.append(f"uncertain_confidence:{det.label}:{det.confidence:.2f}")
            if det.label == "lamp_broken":
                triggers.append("lamp_broken_high_fp_risk")
            if det.confidence > 0.92:
                triggers.append(f"overconfident_single_model:{det.label}")
        for i in range(len(detections)):
            for j in range(i + 1, len(detections)):
                a, b = detections[i], detections[j]
                if a.label == b.label:
                    continue
                if box_iou(a.bbox, b.bbox) >= cfg.conflict_iou_threshold:
                    triggers.append(f"overlapping_classes:{a.label}+{b.label}")
        return bool(triggers), triggers

    def analyze(
        self,
        image_bytes: bytes,
        photo: PhotoInfo | None = None,
        *,
        config: FusionConfig | None = None,
    ) -> FusionAnalysis:
        from detector import DetectorUnavailable

        cfg = config or self.config
        strategy = cfg.strategy.upper()
        t_start = time.perf_counter()
        detections: dict[str, list[Detection] | None] = {
            key: None for key in MODEL_KEYS
        }
        status: dict[str, str] = {key: "not_run" for key in MODEL_KEYS}
        called: list[str] = []
        timings: dict[str, float] = {}
        warnings: list[str] = []
        used_fallback = False

        def call(key: str) -> list[Detection] | None:
            if key not in called:
                called.append(key)
            dets, elapsed, error = self._run_model(key, image_bytes, photo)
            timings[key] = round(elapsed, 3)
            if dets is None:
                detections[key] = None
                status[key] = error or "unavailable"
                return None
            detections[key] = dets
            status[key] = "ok"
            return dets

        if strategy == "E":
            primary = call("yolo11_int8")
            if primary is None:
                used_fallback = True
                warnings.append("cascade_primary_unavailable:fallback_to_secondary")
                for secondary in cfg.cascade_secondary_models:
                    call(secondary)
                active = tuple(
                    key for key in MODEL_KEYS if detections.get(key) is not None
                )
                if not active:
                    raise DetectorUnavailable("all_models_unavailable")
                fuse_cfg = replace(cfg, active_models=active)
            else:
                need_secondary, triggers = self._cascade_needs_secondary(primary)
                if need_secondary:
                    warnings.append(f"cascade_secondary_triggered:{triggers[0]}")
                    for secondary in cfg.cascade_secondary_models:
                        call(secondary)
                    active = tuple(
                        key for key in MODEL_KEYS if detections.get(key) is not None
                    )
                    fuse_cfg = replace(cfg, active_models=active)
                else:
                    fuse_cfg = replace(cfg, active_models=("yolo11_int8",))
        else:
            for key in cfg.active_models:
                call(key)
            active = tuple(key for key in cfg.active_models if detections.get(key) is not None)
            if not active:
                raise DetectorUnavailable("all_models_unavailable")
            fuse_cfg = cfg
            if len(active) < len(cfg.active_models):
                used_fallback = True
                if cfg.require_confirmation:
                    # Never discard all primary findings just because the
                    # confirming model is down: downgrade to ambiguous review.
                    warnings.append(
                        "confirmation_model_unavailable:degraded_to_ambiguous_single_model"
                    )
                    fuse_cfg = replace(
                        cfg,
                        require_confirmation=False,
                        unconfirmed_action="ambiguous",
                        flag_single_model=True,
                        active_models=active,
                    )
                else:
                    fuse_cfg = replace(cfg, active_models=active)

        output = FusionEngine().fuse(
            detections,
            fuse_cfg,
            model_status=status,
            called_models=called,
        )
        if warnings:
            output.warnings = [*warnings, *output.warnings]
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        return FusionAnalysis(
            output=output,
            strategy=strategy,
            called_models=called,
            model_timings_ms=timings,
            latency_ms=round(latency_ms, 2),
            used_fallback=used_fallback,
        )

    def detect(self, photo: PhotoInfo, image_bytes: bytes) -> Any:
        from detector import DetectionResult

        analysis = self.analyze(image_bytes, photo)
        return DetectionResult(
            status="ok",
            findings=analysis.output.findings,
            repair_cost=None,
            warnings=list(analysis.output.warnings),
            model=ModelInfo(
                id=f"fusion:{analysis.strategy}",
                version=FUSION_VERSION,
            ),
        )


# ---------------------------------------------------------------------------
# Explainability visualisation
# ---------------------------------------------------------------------------

MODEL_COLORS = {
    "yolo11_int8": (255, 70, 70),
    "yolo11_fp16": (255, 165, 0),
    "cardd_seg_int8": (0, 170, 255),
}


def draw_fusion_debug(
    image_bytes: bytes,
    output: FusionOutput,
    *,
    title: str | None = None,
) -> bytes:
    """Render per-model boxes, masks, fused boxes, status and reasons."""
    with Image.open(BytesIO(image_bytes)) as img:
        base = img.convert("RGB")
    width, height = base.size
    shown_rejected = output.rejected[:16]
    panel_h = 118 + 32 * max(1, len(output.fused)) + 15 * max(1, len(shown_rejected))
    canvas = Image.new("RGB", (width, height + panel_h), (25, 25, 25))
    canvas.paste(base, (0, 0))
    arr = np.asarray(canvas, dtype=np.float32).copy()

    # 1. CarDD segmentation masks (outline + light fill).
    for item in output.fused:
        if item.mask is not None and item.mask.shape == (height, width):
            mask = item.mask.astype(bool)
            color = np.array((0, 170, 255), dtype=np.float32)
            arr[:height][mask] = 0.78 * arr[:height][mask] + 0.22 * color
    canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # 2. Original per-source detections.
    for item in output.fused:
        for src in item.sources:
            color = MODEL_COLORS.get(src.model, (200, 200, 200))
            x1, y1, x2, y2 = src.bbox
            draw.rectangle([x1, y1, x2, y2], outline=color, width=1)
            tag = f"{src.model} {src.label} {src.confidence:.2f}"
            ty = max(0.0, y1 - 11.0)
            draw.text((x1 + 2, ty), tag, fill=color, font=font)

    # 2b. Rejected per-model detections are shown in grey with a cross.
    for rej in shown_rejected:
        src = rej.detection
        x1, y1, x2, y2 = src.bbox
        grey = (150, 150, 150)
        draw.rectangle([x1, y1, x2, y2], outline=grey, width=1)
        draw.line([x1, y1, x2, y2], fill=grey, width=1)
        draw.line([x1, y2, x2, y1], fill=grey, width=1)
        tag = f"X {src.model} {src.label} {src.confidence:.2f}"
        draw.text((x1 + 2, max(0.0, y1 - 11.0)), tag, fill=grey, font=font)

    # 3. Fused boxes (green accepted, yellow needs review).
    for item in output.fused:
        color = (0, 230, 90) if item.status == "accepted" else (255, 220, 0)
        x1, y1, x2, y2 = item.bbox_xyxy
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        support = "+".join(m.replace("yolo11_", "y").replace("cardd_seg_", "seg")
                           for m in item.supporting_models)
        tag = f"{item.label} {item.confidence:.2f} [{support}] {item.status.upper()}"
        draw.rectangle([x1, max(0, y2 - 12), x1 + 8 * len(tag), y2], fill=(0, 0, 0))
        draw.text((x1 + 2, max(0, y2 - 11)), tag, fill=color, font=font)

    # 4. Text panel: reasons and rejected detections.
    panel = Image.new("RGB", (width, panel_h), (25, 25, 25))
    pdraw = ImageDraw.Draw(panel)
    y = 6
    header = title or f"Fusion strategy {output.strategy}"
    pdraw.text((8, y), header, fill=(255, 255, 255), font=font)
    y += 16
    pdraw.text(
        (8, y),
        "Legend: red=YOLO11 INT8, orange=YOLO11 FP16w, blue=CarDD seg INT8, "
        "green=fused accepted, yellow=needs review.",
        fill=(190, 190, 190),
        font=font,
    )
    y += 20
    for item in output.fused:
        src = ", ".join(
            f"{s.model}:{s.label}={s.confidence:.3f}"
            for s in item.sources
        )
        pdraw.text(
            (8, y),
            f"[{item.status}] {item.label} score={item.confidence:.3f} "
            f"models={'+'.join(item.supporting_models)} reasons={'; '.join(item.reasons)}",
            fill=(0, 230, 90) if item.status == "accepted" else (255, 220, 0),
            font=font,
        )
        y += 15
        pdraw.text((16, y), f"sources: {src}", fill=(170, 170, 170), font=font)
        y += 17
    for rej in shown_rejected:
        detail = rej.detail[:70]
        pdraw.text(
            (8, y),
            f"[rejected] {rej.detection.model} {rej.detection.label} "
            f"{rej.detection.confidence:.3f}: {rej.reason} ({detail})",
            fill=(255, 120, 120),
            font=font,
        )
        y += 15
    if len(output.rejected) > len(shown_rejected):
        pdraw.text(
            (8, y),
            f"... {len(output.rejected) - len(shown_rejected)} more rejected detections",
            fill=(255, 120, 120),
            font=font,
        )
        y += 15
    canvas.paste(panel, (0, height))
    out = BytesIO()
    canvas.save(out, format="JPEG", quality=90)
    return out.getvalue()
