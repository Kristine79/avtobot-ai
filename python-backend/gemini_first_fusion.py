"""Gemini-first Evidence Fusion (P0.9, experimental strategy G).

Independent Vision LLM mode B (cached Gemini responses) is the PRIMARY
semantic source. CV evidence (P0.5/P0.6) is used for:

* localization (bbox / masks) attached to Gemini findings;
* car-part verification of Gemini findings;
* additional evidence and detection of possible LLM misses
  (CV-only candidates are kept, never deleted);
* contradiction checks (type / part / coarse spatial conflicts).

Hard rules (same safety bar as strategy F, which stays unchanged):
- No CV hints are sent to the LLM: mode B responses are independent by
  construction (P0.7.1 cache was produced without any CV context).
- Agreement between models is NOT proof of correctness.
- LLM-only findings are NEVER auto-confirmed.
- CV-only evidence is NEVER removed.
- No coordinates are invented for LLM findings.
- A candidate is rejected ONLY with sufficient explainable grounds
  (currently: exact duplicate within the same LLM response).
- Confidence/status values are NOT calibrated probabilities.
- Repair cost is NOT computed; repair technology is NOT determined from
  a photo.
"""

from __future__ import annotations

from typing import Any

from evidence_fusion import (
    PART_CATALOG,
    extract_cv_evidence,
    extract_llm_evidence,
    part_supported_by_cv,
    unwrap_llm_payload,
)
from multimodal_guard import types_match

ENGINE_VERSION_G = "p09.gemini_first_fusion.v1"
STRATEGY = "G"

# Buckets of the G output. Every claim belongs to exactly one bucket.
BUCKET_PRIMARY = "primary_findings"
BUCKET_ADDITIONAL = "additional_candidates"
BUCKET_CONFLICTS = "conflicts"
BUCKET_REJECTED = "rejected_candidates"


# ---------------------------------------------------------------------------
# Coarse spatial check (deterministic, explainable; never invents geometry)
# ---------------------------------------------------------------------------

_LOC_LEFT = ("left", "лев")
_LOC_RIGHT = ("right", "прав")
_LOC_TOP = ("upper", "top", "верх")
_LOC_BOTTOM = ("lower", "bottom", "низ", "нижн")


def _location_axis_hints(text: Any) -> dict[str, str | None]:
    """Extract coarse horizontal/vertical hints from LLM approximate_location."""
    t = str(text or "").strip().lower()
    horiz = None
    vert = None
    if any(k in t for k in _LOC_LEFT):
        horiz = "left"
    elif any(k in t for k in _LOC_RIGHT):
        horiz = "right"
    if any(k in t for k in _LOC_TOP):
        vert = "top"
    elif any(k in t for k in _LOC_BOTTOM):
        vert = "bottom"
    return {"horizontal": horiz, "vertical": vert}


def _spatial_relation(llm_location_text: Any, cv_bbox: Any, image_size: Any) -> str:
    """Coarse, conservative spatial consistency check.

    Returns one of:
    - "not_computable" (no LLM geometry / no hints / no image size);
    - "consistent" (hints and bbox centroid agree);
    - "mismatch" (hints explicitly contradict the bbox centroid cell).
    A mismatch is a *possible* conflict signal, never proof.
    """
    hints = _location_axis_hints(llm_location_text)
    if not hints["horizontal"] and not hints["vertical"]:
        return "not_computable"
    if not cv_bbox or len(cv_bbox) != 4 or not image_size:
        return "not_computable"
    try:
        width, height = float(image_size[0]), float(image_size[1])
        x1, y1, x2, y2 = (float(v) for v in cv_bbox)
    except (TypeError, ValueError, IndexError):
        return "not_computable"
    if width <= 0 or height <= 0 or x2 <= x1 or y2 <= y1:
        return "not_computable"
    cx = (x1 + x2) / 2.0 / width
    cy = (y1 + y2) / 2.0 / height
    horiz_cell = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
    vert_cell = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "center"
    if hints["horizontal"] and horiz_cell != "center" and hints["horizontal"] != horiz_cell:
        return "mismatch"
    if hints["vertical"] and vert_cell != "center" and hints["vertical"] != vert_cell:
        return "mismatch"
    return "consistent"


# ---------------------------------------------------------------------------
# Part relation (P0.8 semantics, reused normalization)
# ---------------------------------------------------------------------------

def _part_relation_g(cv_part_group: str, llm_part_group: str) -> str:
    if cv_part_group == "unknown" or llm_part_group == "unknown":
        return "unknown_part"
    if cv_part_group == llm_part_group:
        return "exact_part"
    fender_groups = {"front_fender", "rear_quarter_panel", "fender_unknown"}
    if cv_part_group in fender_groups and llm_part_group in fender_groups:
        return "compatible_part"
    return "part_conflict"


def _match_score_g(tr: str, pr: str, cv: dict[str, Any]) -> int:
    score = 0
    if tr == "exact_type":
        score += 3
    elif tr == "compatible_type":
        score += 2
    if pr == "exact_part":
        score += 3
    elif pr == "compatible_part":
        score += 2
    elif pr == "unknown_part":
        score += 1
    # Prefer CV evidence that actually localizes (bbox/mask present).
    if cv.get("bbox_xyxy"):
        score += 1
    if cv.get("mask_present"):
        score += 1
    return score


# ---------------------------------------------------------------------------
# Claim construction
# ---------------------------------------------------------------------------

def _photo_bad(photo: dict[str, Any]) -> bool:
    return bool(
        photo.get("photo_sufficient") is False
        or photo.get("image_quality") == "insufficient"
    )


def _llm_artifact(llm: dict[str, Any], photo: dict[str, Any]) -> bool:
    """Artifact relevant for status downgrade.

    Per-damage ``artifact_likelihood`` always counts. Image-level artifacts
    count only when the LLM itself marked them as affecting interpretation;
    harmless notes (affects_interpretation=False) stay in artifact_flags for
    transparency but do not lower the status.
    """
    if llm.get("artifact_likelihood") not in (None, "none"):
        return True
    for a in photo.get("artifacts") or []:
        kind = (a or {}).get("kind") if isinstance(a, dict) else getattr(a, "kind", None)
        affects = (a or {}).get("affects_interpretation") if isinstance(a, dict) else getattr(a, "affects_interpretation", None)
        if kind and kind != "none" and affects is True:
            return True
    return False


def _make_g_claim(
    *,
    image_id: str,
    bucket: str,
    canonical_type: str | None,
    part_group: str | None,
    part_raw: Any,
    side: str,
    supporting: list[dict[str, Any]],
    conflicting: list[dict[str, Any]],
    status: str,
    reasons: list[str],
    needs_review: bool,
    needs_additional_photos: bool,
    conflict: bool,
    photo: dict[str, Any],
    cv_verification: dict[str, Any] | None = None,
    duplicate_of: str | None = None,
) -> dict[str, Any]:
    ev_ids = [e["evidence_id"] for e in (supporting + conflicting)]
    claim_id = f"{image_id}:g_claim:" + "_".join(ev_ids)[:180]
    cv_evs = [e for e in supporting + conflicting if e.get("source_type") == "cv_damage"]
    llm_evs = [e for e in supporting + conflicting if e.get("source_type") == "llm_damage"]
    bbox = None
    mask_present = False
    for e in cv_evs:
        if e.get("bbox_xyxy") and bbox is None:
            bbox = e.get("bbox_xyxy")
        if e.get("mask_present"):
            mask_present = True
    if status == "confirmed":
        repair_eligibility = "eligible_for_preliminary_estimate"
    elif status in {"probable", "uncertain"}:
        repair_eligibility = "requires_user_confirmation"
    else:
        repair_eligibility = "excluded_from_auto_estimate"
    return {
        "claim_id": claim_id,
        "image_id": image_id,
        "bucket": bucket,
        "canonical_type": canonical_type or "unknown",
        "part_group": part_group or "unknown",
        "part_raw": part_raw,
        "part_cv_supported": part_supported_by_cv(part_group or "unknown"),
        "side": side or "unspecified",
        "bbox_xyxy": bbox,  # only from CV evidence; never invented for LLM
        "mask_present": mask_present,
        "status": status,
        "status_reasons": list(dict.fromkeys(reasons)),
        "needs_review": bool(needs_review or status != "confirmed"),
        "needs_additional_photos": bool(
            needs_additional_photos or photo.get("additional_views_recommended")
        ),
        "recommended_views": list(photo.get("recommended_views") or []),
        "conflict": bool(conflict),
        "duplicate_of": duplicate_of,
        "cv_verification": cv_verification,
        "supporting_evidence_ids": [e["evidence_id"] for e in supporting],
        "conflicting_evidence_ids": [e["evidence_id"] for e in conflicting],
        "source_confidences": {
            "cv_confidence_uncalibrated": [e.get("confidence_uncalibrated") for e in cv_evs],
            "cv_mapping_confidence_uncalibrated": [
                e.get("mapping_confidence_uncalibrated") for e in cv_evs
            ],
            "llm_certainty": [e.get("certainty") for e in llm_evs],
            "llm_visible_severity": [e.get("visible_severity") for e in llm_evs],
        },
        "provenance": {
            "strategy": STRATEGY,
            "cv_sources": [e.get("provenance") for e in cv_evs],
            "llm_sources": [e.get("provenance") for e in llm_evs],
            "engine_version": ENGINE_VERSION_G,
            "llm_independence": "mode_b_cached_response_no_cv_context_sent",
        },
        "evidence": {
            "cv": [e for e in supporting + conflicting if e.get("source_type") == "cv_damage"],
            "llm": [
                e for e in supporting + conflicting if e.get("source_type") == "llm_damage"
            ],
        },
        "repair_eligibility": repair_eligibility,
        "repair_cost": None,
        "is_calibrated_probability": False,
    }


# ---------------------------------------------------------------------------
# P0.9 repair-estimation damage contract (stable shape for a future stage)
# ---------------------------------------------------------------------------

def claim_to_damage_contract(claim: dict[str, Any]) -> dict[str, Any]:
    """Stable per-damage contract for the future repair estimation stage.

    Severity is only the LLM's *visible_severity* subjective category when
    present; otherwise severity=None and severity_unknown=True. Repair cost
    and repair technology are never derived here.
    """
    llm_evs = claim.get("evidence", {}).get("llm") or []
    severity = None
    for e in llm_evs:
        vs = e.get("visible_severity")
        if vs and vs != "unknown":
            severity = vs
            break
    severity_unknown = severity is None
    status = claim.get("status")
    notes = ["repair_technology_not_determined_from_photo_alone"]
    if claim.get("part_cv_supported") is False:
        notes.append("part_outside_current_cv_catalog_semantic_only")
    if claim.get("conflict"):
        notes.append("unresolved_conflict_requires_review")
    return {
        "damage_id": claim.get("claim_id"),
        "vehicle_part": claim.get("part_group"),
        "damage_type": claim.get("canonical_type"),
        "side": claim.get("side", "unspecified"),
        "severity": severity,
        "severity_unknown": severity_unknown,
        "evidence": {
            "supporting_evidence_ids": list(claim.get("supporting_evidence_ids") or []),
            "conflicting_evidence_ids": list(claim.get("conflicting_evidence_ids") or []),
            "cv_evidence_count": len(claim.get("evidence", {}).get("cv") or []),
            "llm_evidence_count": len(claim.get("evidence", {}).get("llm") or []),
            "bbox_xyxy": claim.get("bbox_xyxy"),
            "mask_present": bool(claim.get("mask_present")),
        },
        "confidence_status": status,
        "needs_user_confirmation": bool(
            claim.get("needs_review") or status != "confirmed"
        ),
        "needs_additional_photos": bool(claim.get("needs_additional_photos")),
        "repair_eligibility": claim.get("repair_eligibility"),
        "repair_cost": None,
        "is_calibrated_probability": False,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Main fusion entry point (strategy G)
# ---------------------------------------------------------------------------

def _normalize_dup_key(ev: dict[str, Any]) -> tuple:
    loc = " ".join(str(ev.get("approximate_location") or "").lower().split())
    text = " ".join(str(ev.get("evidence_text") or "").lower().split())
    return (
        ev.get("damage_type_canonical") or "unknown",
        ev.get("part_group") or "unknown",
        loc,
        text,
    )


def fuse_evidence_gemini_first(
    row: dict[str, Any],
    llm_analysis: Any | None,
    *,
    provider: str | None = None,
    model_id: str | None = None,
    mode: str = "B",
) -> dict[str, Any]:
    """Fuse one image: Gemini mode B is primary semantics, CV verifies/localizes."""
    image_id = row.get("image_id")
    cv_evidence = extract_cv_evidence(row)
    llm_evidence: list[dict[str, Any]] = []
    photo: dict[str, Any] = {}
    cv_available = row is not None and (
        row.get("mapping") is not None or row.get("parts") is not None
    )
    llm_error = None
    llm_available = False
    if llm_analysis is not None:
        if isinstance(llm_analysis, dict) and llm_analysis.get("ok") is False:
            llm_error = (
                llm_analysis.get("error_kind") or llm_analysis.get("error") or "llm_error"
            )
        else:
            unwrapped = unwrap_llm_payload(llm_analysis)
            if unwrapped is None:
                llm_error = "llm_payload_missing"
            else:
                llm_available = True
                llm_evidence, photo = extract_llm_evidence(
                    unwrapped, image_id=image_id, provider=provider, model_id=model_id, mode=mode
                )

    image_size = row.get("image_size") or row.get("image_width_height")

    primary: list[dict[str, Any]] = []
    additional: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    used_cv: set[str] = set()

    # --- Pass 0: within-source LLM exact duplicates -> rejected -------------
    seen_keys: dict[tuple, str] = {}
    unique_llm: list[dict[str, Any]] = []
    for ev in llm_evidence:
        key = _normalize_dup_key(ev)
        if key in seen_keys:
            rejected.append(
                _make_g_claim(
                    image_id=image_id,
                    bucket=BUCKET_REJECTED,
                    canonical_type=ev.get("damage_type_canonical"),
                    part_group=ev.get("part_group"),
                    part_raw=ev.get("part_raw"),
                    side=ev.get("side", "unspecified"),
                    supporting=[ev],
                    conflicting=[],
                    status="rejected",
                    reasons=[
                        "duplicate_within_source",
                        "exact_same_type_part_location_and_evidence_text",
                        f"duplicate_of:{seen_keys[key]}",
                    ],
                    needs_review=False,
                    needs_additional_photos=False,
                    conflict=False,
                    photo=photo,
                    duplicate_of=seen_keys[key],
                )
            )
        else:
            seen_keys[key] = ev["evidence_id"]
            unique_llm.append(ev)

    # --- Pass 1: Gemini-first primary findings with CV verification ---------
    for llm in unique_llm:
        best = None
        relations: list[tuple[dict[str, Any], str, str, str]] = []
        for cv in cv_evidence:
            if cv["evidence_id"] in used_cv:
                continue
            tr = types_match(cv.get("damage_type_raw"), llm.get("damage_type_raw"))
            pr = _part_relation_g(cv.get("part_group", "unknown"), llm.get("part_group", "unknown"))
            spatial = _spatial_relation(
                llm.get("approximate_location"), cv.get("bbox_xyxy"), image_size
            )
            if tr in {"exact_type", "compatible_type"} and pr in {
                "exact_part",
                "compatible_part",
                "unknown_part",
            }:
                score = _match_score_g(tr, pr, cv)
                if best is None or score > best[0]:
                    best = (score, cv, tr, pr, spatial)
            elif tr == "type_conflict" or pr == "part_conflict":
                relations.append((cv, tr, pr, spatial))

        artifact = _llm_artifact(llm, photo)
        llm_uncertain = llm.get("certainty") == "uncertain"

        if best is not None:
            _, cv, tr, pr, spatial = best
            used_cv.add(cv["evidence_id"])
            reasons = [
                "gemini_first_primary_semantics",
                f"type:{tr}",
                f"part:{pr}",
            ]
            needs_review = False
            cv_mapping_status = cv.get("mapping_status")
            if spatial == "mismatch":
                reasons.append("spatial_location_text_vs_bbox_mismatch_possible")
                needs_review = True
            if artifact:
                reasons.append("llm_artifact_possible")
                needs_review = True
            if _photo_bad(photo):
                reasons.append("photo_insufficient")
                needs_review = True
            if llm_uncertain:
                reasons.append("llm_uncertain")
                needs_review = True
            if cv_mapping_status in {"ambiguous", "unassigned"}:
                reasons.append("cv_mapping_not_confirmed")
                needs_review = True
            llm_group = llm.get("part_group", "unknown")
            if llm_group != "unknown" and not part_supported_by_cv(llm_group):
                reasons.append("part_not_supported_by_current_cv_model")
            if needs_review:
                status = "probable"
            else:
                status = "confirmed"
                reasons.append("agreement_is_not_proof_but_sources_consistent")
            cv_verification = {
                "cv_evidence_id": cv["evidence_id"],
                "type_relation": tr,
                "part_relation": pr,
                "spatial_check": spatial,
                "bbox_xyxy": cv.get("bbox_xyxy"),
                "mask_present": bool(cv.get("mask_present")),
                "cv_mapping_status": cv_mapping_status,
                "note": "cv_verifies_localization_only_semantics_from_llm",
            }
            claim = _make_g_claim(
                image_id=image_id,
                bucket=BUCKET_PRIMARY,
                canonical_type=llm.get("damage_type_canonical"),
                part_group=llm.get("part_group"),
                part_raw=llm.get("part_raw"),
                side=(
                    llm.get("side")
                    if llm.get("side") != "unspecified"
                    else cv.get("side", "unspecified")
                ),
                supporting=[llm, cv],
                conflicting=[],
                status=status,
                reasons=reasons,
                needs_review=needs_review,
                needs_additional_photos=_photo_bad(photo),
                conflict=False,
                photo=photo,
                cv_verification=cv_verification,
            )
            primary.append(claim)
            continue

        # No compatible CV match. Hard contradiction candidates?
        hard = [r for r in relations if (r[1] == "type_conflict" and r[2] in {"exact_part", "compatible_part"})
                or (r[1] in {"exact_type", "compatible_type"} and r[2] == "part_conflict")]
        if hard:
            cv, tr, pr, spatial = hard[0]
            used_cv.add(cv["evidence_id"])
            reasons = [
                "gemini_first_primary_semantics",
                f"type:{tr}",
                f"part:{pr}",
            ]
            if tr == "type_conflict":
                reasons.append("same_part_different_type_possible_different_physical_damage")
                reasons.append(f"cv_type:{cv.get('damage_type_canonical')}")
                reasons.append(f"llm_type:{llm.get('damage_type_canonical')}")
            if pr == "part_conflict":
                reasons.append("same_or_compatible_type_different_part")
                reasons.append(f"cv_part:{cv.get('part_group')}")
                reasons.append(f"llm_part:{llm.get('part_group')}")
            if spatial == "mismatch":
                reasons.append("spatial_location_text_vs_bbox_mismatch_possible")
            if artifact:
                reasons.append("llm_artifact_possible")
            if _photo_bad(photo):
                reasons.append("photo_insufficient")
            conflicts.append(
                _make_g_claim(
                    image_id=image_id,
                    bucket=BUCKET_CONFLICTS,
                    canonical_type=llm.get("damage_type_canonical"),
                    part_group=llm.get("part_group"),
                    part_raw=llm.get("part_raw"),
                    side=llm.get("side", "unspecified"),
                    supporting=[llm],
                    conflicting=[cv],
                    status="uncertain",
                    reasons=reasons + ["conflict_never_auto_resolved"],
                    needs_review=True,
                    needs_additional_photos=_photo_bad(photo),
                    conflict=True,
                    photo=photo,
                    cv_verification={
                        "cv_evidence_id": cv["evidence_id"],
                        "type_relation": tr,
                        "part_relation": pr,
                        "spatial_check": spatial,
                        "bbox_xyxy": cv.get("bbox_xyxy"),
                        "mask_present": bool(cv.get("mask_present")),
                        "cv_mapping_status": cv.get("mapping_status"),
                        "note": "conflict_recorded_both_sides_kept",
                    },
                )
            )
            continue

        # LLM-only finding: primary bucket, never auto-confirmed, no coords.
        reasons = ["llm_only_evidence", "llm_only_not_auto_confirmed"]
        if not cv_available:
            reasons.append("cv_unavailable")
        else:
            reasons.append("not_found_by_cv_not_proof")
        if artifact:
            reasons.append("possible_artifact")
        if _photo_bad(photo):
            reasons.append("photo_insufficient")
        if llm_uncertain:
            reasons.append("llm_uncertain")
        llm_group = llm.get("part_group", "unknown")
        if llm_group != "unknown" and not part_supported_by_cv(llm_group):
            reasons.append("part_not_supported_by_current_cv_model")
        primary.append(
            _make_g_claim(
                image_id=image_id,
                bucket=BUCKET_PRIMARY,
                canonical_type=llm.get("damage_type_canonical"),
                part_group=llm.get("part_group"),
                part_raw=llm.get("part_raw"),
                side=llm.get("side", "unspecified"),
                supporting=[llm],
                conflicting=[],
                status="uncertain",
                reasons=reasons,
                needs_review=True,
                needs_additional_photos=_photo_bad(photo),
                conflict=False,
                photo=photo,
                cv_verification=None,
            )
        )

    # --- Pass 2: unmatched CV -> additional candidates (never deleted) ------
    for cv in cv_evidence:
        if cv["evidence_id"] in used_cv:
            continue
        reasons = [
            "cv_only_evidence",
            "cv_not_removed_without_llm_confirmation",
            "possible_llm_miss_needs_review",
        ]
        needs_photos = False
        if not llm_available:
            reasons.append("llm_unavailable" if not llm_error else f"llm_unavailable:{llm_error}")
        elif photo.get("damage_present") == "no":
            reasons.append("llm_reported_no_damage_but_not_disproof")
        elif photo.get("damage_present") == "uncertain" or _photo_bad(photo):
            reasons.append("llm_uncertain_or_photo_insufficient")
            needs_photos = True
        else:
            reasons.append("llm_did_not_report_matching_damage")
        if cv.get("mapping_status") in {"ambiguous", "unassigned"}:
            reasons.append("cv_mapping_needs_review")
        status = (
            "probable"
            if cv.get("mapping_status") == "confirmed"
            and llm_available
            and photo.get("damage_present") != "no"
            else "uncertain"
        )
        additional.append(
            _make_g_claim(
                image_id=image_id,
                bucket=BUCKET_ADDITIONAL,
                canonical_type=cv.get("damage_type_canonical"),
                part_group=cv.get("part_group"),
                part_raw=cv.get("part_raw"),
                side=cv.get("side", "unspecified"),
                supporting=[cv],
                conflicting=[],
                status=status,
                reasons=reasons,
                needs_review=True,
                needs_additional_photos=needs_photos,
                conflict=False,
                photo=photo,
                cv_verification=None,
            )
        )

    # --- Pass 3: presence-only fallback (LLM yes/uncertain, nothing else) ---
    if not primary and not additional and not conflicts and llm_available:
        dp = photo.get("damage_present")
        if dp in {"yes", "uncertain"}:
            primary.append(
                _make_g_claim(
                    image_id=image_id,
                    bucket=BUCKET_PRIMARY,
                    canonical_type="unknown",
                    part_group="unknown",
                    part_raw=None,
                    side="unspecified",
                    supporting=[],
                    conflicting=[],
                    status="uncertain",
                    reasons=[
                        "llm_reported_damage_but_no_structured_damage_items",
                        f"llm_damage_present:{dp}",
                    ],
                    needs_review=True,
                    needs_additional_photos=bool(
                        photo.get("additional_views_recommended")
                        or photo.get("photo_sufficient") is False
                    ),
                    conflict=False,
                    photo=photo,
                    cv_verification=None,
                )
            )

    claims = primary + additional + conflicts + rejected
    contracts = [claim_to_damage_contract(c) for c in claims if c["status"] != "rejected"]

    status_counts: dict[str, int] = {}
    for c in claims:
        status_counts[c["status"]] = status_counts.get(c["status"], 0) + 1

    summary = {
        "image_id": image_id,
        "strategy": STRATEGY,
        "engine_version": ENGINE_VERSION_G,
        "mode": mode,
        "provider": provider,
        "model_id": model_id,
        "llm_independence": "mode_b_cached_response_no_cv_context_sent",
        "cv_available": cv_available,
        "llm_available": llm_available,
        "llm_error": llm_error,
        "cv_evidence_count": len(cv_evidence),
        "llm_evidence_count": len(llm_evidence),
        "claims_total": len(claims),
        "bucket_counts": {
            BUCKET_PRIMARY: len(primary),
            BUCKET_ADDITIONAL: len(additional),
            BUCKET_CONFLICTS: len(conflicts),
            BUCKET_REJECTED: len(rejected),
        },
        "status_counts": status_counts,
        "conflict_count": len(conflicts),
        "needs_review_count": sum(1 for c in claims if c.get("needs_review")),
        "user_confirmations_required": sum(
            1 for c in contracts if c.get("needs_user_confirmation")
        ),
        "needs_additional_photos": any(
            c.get("needs_additional_photos") for c in claims
        )
        or bool(photo.get("additional_views_recommended")),
        "eligible_for_preliminary_estimate": sum(
            1 for c in claims if c.get("repair_eligibility") == "eligible_for_preliminary_estimate"
        ),
        "requires_user_confirmation": sum(
            1 for c in claims if c.get("repair_eligibility") == "requires_user_confirmation"
        ),
        "excluded_from_auto_estimate": sum(
            1 for c in claims if c.get("repair_eligibility") == "excluded_from_auto_estimate"
        ),
        "llm_damage_present": photo.get("damage_present"),
        "llm_photo_sufficient": photo.get("photo_sufficient"),
        "llm_uncertainty_level": photo.get("uncertainty_level"),
        "cv_evidence_preserved": len(cv_evidence),
        "cv_evidence_removed": 0,
    }

    return {
        "image_id": image_id,
        "strategy": STRATEGY,
        "engine_version": ENGINE_VERSION_G,
        "photo_context": photo,
        "cv_evidence": cv_evidence,
        "llm_evidence": llm_evidence,
        "primary_findings": primary,
        "additional_candidates": additional,
        "conflicts": conflicts,
        "rejected_candidates": rejected,
        "claims": claims,
        "damage_contracts": contracts,
        "summary": summary,
    }


def g_claims_to_predictions(
    fusion_result: dict[str, Any],
    *,
    include_buckets: set[str] | None = None,
    include_statuses: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Convert G claims into benchmark prediction records.

    Default: primary findings + conflicts (the user-visible semantic output),
    excluding rejected duplicates. Additional CV-only candidates are included
    only when explicitly requested, so the benchmark can show both views
    without ever hiding them from the stored result.
    """
    allowed_buckets = (
        include_buckets
        if include_buckets is not None
        else {BUCKET_PRIMARY, BUCKET_CONFLICTS}
    )
    out = []
    for c in fusion_result.get("claims") or []:
        if c.get("bucket") not in allowed_buckets:
            continue
        if include_statuses is not None and c.get("status") not in include_statuses:
            continue
        out.append(
            {
                "source": "gemini_first_fusion",
                "claim_id": c.get("claim_id"),
                "bucket": c.get("bucket"),
                "damage_type": c.get("canonical_type"),
                "canonical_type": c.get("canonical_type"),
                "part_name": c.get("part_group"),
                "part_groups": [c.get("part_group") or "unknown"],
                "certainty": c.get("status"),
                "status": c.get("status"),
                "bbox_xyxy": c.get("bbox_xyxy"),
                "needs_review": c.get("needs_review"),
                "conflict": c.get("conflict"),
                "repair_eligibility": c.get("repair_eligibility"),
            }
        )
    return out


__all__ = [
    "BUCKET_ADDITIONAL",
    "BUCKET_CONFLICTS",
    "BUCKET_PRIMARY",
    "BUCKET_REJECTED",
    "ENGINE_VERSION_G",
    "STRATEGY",
    "claim_to_damage_contract",
    "fuse_evidence_gemini_first",
    "g_claims_to_predictions",
]
