"""Deterministic Evidence Fusion Engine (P0.8, experimental).

Merges CV damage evidence (P0.5/P0.6) with independent Vision LLM evidence
(P0.7) into explainable fused damage claims.

Hard rules:
- Agreement between models is NOT proof of correctness.
- CV findings are NEVER removed because LLM did not confirm them.
- LLM-only findings are NEVER auto-confirmed.
- No coordinates are invented for LLM-only findings.
- Confidence/status values are NOT calibrated probabilities.
- Repair cost is NOT computed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from multimodal_guard import (
    extract_cv_findings,
    extract_llm_damages,
    normalize_cv_part,
    normalize_damage_type,
    part_groups_from_text,
    parts_match,
    types_match,
)

ENGINE_VERSION = "p08.evidence_fusion.v1"

# Normalized part catalog for P0.8. Includes parts that current CV parts model
# may not support (fender/quarter panel/rocker/pillar/roof side variants).
# "semantic_only" means LLM may name it, but CV support is absent/unknown.
PART_CATALOG: dict[str, dict[str, Any]] = {
    "front_bumper": {"ru": "передний бампер", "cv_supported": True},
    "back_bumper": {"ru": "задний бампер", "cv_supported": True},
    "hood": {"ru": "капот", "cv_supported": True},
    "front_glass": {"ru": "лобовое стекло", "cv_supported": True},
    "back_glass": {"ru": "заднее стекло", "cv_supported": True},
    "front_light": {"ru": "передняя фара/фонарь", "cv_supported": True},
    "back_light": {"ru": "задний фонарь", "cv_supported": True},
    "front_door": {"ru": "передняя дверь", "cv_supported": True},
    "back_door": {"ru": "задняя дверь", "cv_supported": True},
    "trunk_or_tailgate": {"ru": "багажник/крышка багажника", "cv_supported": True},
    "mirror": {"ru": "зеркало", "cv_supported": True},
    "wheel": {"ru": "колесо/шина", "cv_supported": True},
    "roof": {"ru": "крыша", "cv_supported": False},  # not in current CV catalog
    "front_fender": {"ru": "переднее крыло", "cv_supported": False},
    "rear_quarter_panel": {"ru": "заднее крыло/четверть кузова", "cv_supported": False},
    "fender_unknown": {"ru": "крыло (сторона не уточнена)", "cv_supported": False},
    "rocker_panel": {"ru": "порог", "cv_supported": False},
    "pillar": {"ru": "стойка кузова", "cv_supported": False},
    "unknown": {"ru": "не определена", "cv_supported": False},
}

# Extended keywords for P0.8 (superset of multimodal_guard semantics).
# We keep using guard.part_groups_from_text for base matching and add explicit
# normalization for new classes.
P08_PART_ALIASES: list[tuple[str, tuple[str, ...]]] = [
    ("front_fender", ("front fender", "front wing", "переднее крыло", "передняя крыло")),
    ("rear_quarter_panel", (
        "rear quarter", "quarter panel", "rear fender", "rear wing",
        "заднее крыло", "задняя четверть", "четверть кузова", "крыло заднее",
    )),
    ("rocker_panel", ("rocker panel", "sill panel", "side skirt", "порог")),
    ("pillar", ("pillar", "стойка")),
    ("roof", ("roof", "крыша")),
]

SIDE_RE = {
    "left": ("left", "лев", "водитель"),
    "right": ("right", "прав", "пассажир"),
    "front": ("front", "передн"),
    "rear": ("rear", "back", "задн"),
}


def normalize_part_group_p08(value: Any, *, cv_label: bool = False) -> str:
    """Normalize a part name to P0.8 canonical group."""
    if value is None:
        return "unknown"
    text = str(value).strip().lower().replace("-", " ").replace("_", " ")
    text = " ".join(text.split())
    if not text:
        return "unknown"
    # CV labels use existing mapping first.
    if cv_label:
        base = normalize_cv_part(str(value).replace(" ", "_"))
        if base != "unknown":
            return base
    # explicit P0.8 aliases
    for canonical, keys in P08_PART_ALIASES:
        for k in keys:
            if k in text:
                return canonical
    # fallback to existing guard groups
    groups = part_groups_from_text(value)
    if "fender" in groups:
        # guard uses generic fender; keep unknown side unless text says front/rear
        if any(k in text for k in ("front", "передн")):
            return "front_fender"
        if any(k in text for k in ("rear", "back", "задн", "quarter")):
            return "rear_quarter_panel"
        return "fender_unknown"
    if len(groups) == 1:
        return next(iter(groups))
    if groups and groups != {"unknown"}:
        # ambiguous text ("door" without side) -> unknown for safety
        return "unknown"
    return "unknown"


def infer_side(value: Any, *, cv_part_label: str | None = None) -> str:
    """Infer side only when explicitly present in source labels/text."""
    text = str(value or "").lower().replace("_", " ")
    cv = str(cv_part_label or "").lower()
    # CV labels are explicit when they contain left/right
    if "left" in cv:
        return "left"
    if "right" in cv:
        return "right"
    if "left" in text or "лев" in text:
        return "left"
    if "right" in text or "прав" in text:
        return "right"
    # front/rear are represented by part groups; do not emit as "side".
    return "unspecified"


def part_supported_by_cv(canonical_group: str) -> bool:
    info = PART_CATALOG.get(canonical_group)
    return bool(info and info.get("cv_supported"))


def _evidence_id(image_id: str, source: str, idx: int) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(image_id))
    return f"{safe}:{source}:{idx}"


def extract_cv_evidence(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Build normalized CV damage evidence items from a saved P0.6 row."""
    out: list[dict[str, Any]] = []
    image_id = row.get("image_id")
    for f in extract_cv_findings(row):
        raw_part = f.get("primary_part")
        group = normalize_part_group_p08(raw_part, cv_label=True)
        out.append({
            "evidence_id": _evidence_id(image_id, "cv", int(f.get("index") or len(out))),
            "image_id": image_id,
            "source_type": "cv_damage",
            "source_name": "cv_pipeline_fusion_c_parts_mapping",
            "mode": "A",
            "damage_type_raw": f.get("label"),
            "damage_type_canonical": normalize_damage_type(f.get("label")),
            "part_raw": raw_part,
            "part_group": group,
            "side": infer_side(None, cv_part_label=raw_part),
            "bbox_xyxy": f.get("bbox_xyxy"),
            "mask_present": bool(f.get("has_damage_mask")),
            "confidence_uncalibrated": f.get("confidence_uncalibrated"),
            "mapping_status": f.get("mapping_status"),
            "mapping_confidence_uncalibrated": f.get("mapping_confidence_uncalibrated"),
            "alternative_parts": list(f.get("alternative_parts") or []),
            "reasons": list(f.get("reasons") or []),
            "artifact_flags": [],
            "photo_sufficient": None,
            "provenance": {"source": "cv", "pipeline": "p06_fusion_c_parts_mapping"},
            "is_calibrated_probability": False,
            "raw": f,
        })
    return out


def unwrap_llm_payload(payload: Any) -> Any:
    """Accept VisionAnalysis, dict, or cached record with 'parsed'."""
    if payload is None:
        return None
    if hasattr(payload, "model_dump"):
        return payload
    if isinstance(payload, dict):
        # cache record shape
        if "parsed" in payload and isinstance(payload.get("parsed"), dict):
            return payload["parsed"]
        # direct analysis dict
        if "schema_version" in payload or "damage_present" in payload:
            return payload
        # maybe nested
        for k in ("analysis", "result", "response_json"):
            v = payload.get(k)
            if isinstance(v, dict) and ("damage_present" in v or "schema_version" in v):
                return v
    return payload


def extract_llm_evidence(analysis: Any, *, image_id: str, provider: str | None, model_id: str | None, mode: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build normalized LLM evidence items from VisionAnalysis/dict/cache record."""
    analysis = unwrap_llm_payload(analysis)
    if analysis is None:
        return [], {}
    data = analysis.model_dump() if hasattr(analysis, "model_dump") else (analysis if isinstance(analysis, dict) else {})
    photo = {
        "image_quality": data.get("image_quality"),
        "photo_sufficient": data.get("photo_sufficient"),
        "insufficiency_reasons": list(data.get("insufficiency_reasons") or []),
        "additional_views_recommended": bool(data.get("additional_views_recommended")),
        "recommended_views": list(data.get("recommended_views") or []),
        "damage_present": data.get("damage_present"),
        "uncertainty_level": data.get("uncertainty_level"),
        "uncertainty_reasons": list(data.get("uncertainty_reasons") or []),
        "artifacts": list(data.get("artifacts") or []),
    }
    out: list[dict[str, Any]] = []
    for d in extract_llm_damages(analysis):
        raw_part = d.get("part_name")
        group = normalize_part_group_p08(raw_part, cv_label=False)
        artifact_flags = []
        al = d.get("artifact_likelihood")
        if al and al != "none":
            artifact_flags.append(str(al))
        # also include global artifacts
        for a in photo.get("artifacts") or []:
            kind = (a or {}).get("kind") if isinstance(a, dict) else getattr(a, "kind", None)
            if kind and kind != "none" and str(kind) not in artifact_flags:
                artifact_flags.append(str(kind))
        out.append({
            "evidence_id": _evidence_id(image_id, f"llm{mode}", int(d.get("index") or len(out))),
            "image_id": image_id,
            "source_type": "llm_damage",
            "source_name": f"vision_llm_mode_{mode}",
            "mode": mode,
            "damage_type_raw": d.get("damage_type"),
            "damage_type_canonical": normalize_damage_type(d.get("damage_type")),
            "part_raw": raw_part,
            "part_group": group,
            "side": infer_side(raw_part),
            "bbox_xyxy": None,  # never invented
            "mask_present": False,
            "confidence_uncalibrated": None,
            "certainty": d.get("certainty"),
            "visible_severity": d.get("visible_severity"),
            "approximate_location": d.get("approximate_location"),
            "evidence_text": d.get("evidence"),
            "artifact_likelihood": al,
            "artifact_flags": artifact_flags,
            "photo_sufficient": data.get("photo_sufficient"),
            "provenance": {"source": "vision_llm", "provider": provider, "model_id": model_id, "mode": mode},
            "is_calibrated_probability": False,
            "raw": {k: v for k, v in d.items() if k != "_raw"},
        })
    return out, photo


def _type_relation(cv_type: Any, llm_type: Any) -> str:
    return types_match(cv_type, llm_type)


def _part_relation(cv_part_group: str, llm_part_group: str) -> str:
    if cv_part_group == "unknown" or llm_part_group == "unknown":
        return "unknown_part"
    if cv_part_group == llm_part_group:
        return "exact_part"
    # compatible generic fender mapping
    fender_groups = {"front_fender", "rear_quarter_panel", "fender_unknown"}
    if cv_part_group in fender_groups and llm_part_group in fender_groups:
        return "compatible_part"
    return "part_conflict"


def _match_score(tr: str, pr: str, llm: dict[str, Any]) -> int:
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
    if llm.get("certainty") == "certain":
        score += 1
    elif llm.get("certainty") == "probable":
        score += 0
    # penalize artifact-likely LLM claims
    if llm.get("artifact_likelihood") not in (None, "none"):
        score -= 1
    return score


def _status_for_match(tr: str, pr: str, cv: dict[str, Any], llm: dict[str, Any], photo: dict[str, Any]) -> tuple[str, list[str], bool, bool]:
    reasons = [f"type:{tr}", f"part:{pr}"]
    needs_review = False
    conflict = False
    photo_bad = photo.get("photo_sufficient") is False or photo.get("image_quality") == "insufficient"
    artifact = llm.get("artifact_likelihood") not in (None, "none")
    llm_uncertain = llm.get("certainty") == "uncertain"
    cv_unconfirmed = cv.get("mapping_status") in {"ambiguous", "unassigned"}

    if tr in {"exact_type", "compatible_type"} and pr in {"exact_part", "compatible_part"}:
        if photo_bad or artifact or llm_uncertain:
            status = "probable"
            needs_review = True
            if artifact:
                reasons.append("llm_artifact_possible")
            if photo_bad:
                reasons.append("photo_insufficient")
            if llm_uncertain:
                reasons.append("llm_uncertain")
        elif cv_unconfirmed:
            status = "probable"
            needs_review = True
            reasons.append("cv_mapping_not_confirmed")
        else:
            status = "confirmed"
            reasons.append("agreement_is_not_proof_but_sources_consistent")
        return status, reasons, needs_review, conflict

    # partial match
    needs_review = True
    conflict = True
    if tr in {"exact_type", "compatible_type"} and pr == "part_conflict":
        reasons.append("same_or_compatible_type_different_part")
    elif tr == "type_conflict" and pr in {"exact_part", "compatible_part"}:
        reasons.append("same_part_different_type_possible_different_physical_damage")
    elif tr == "type_conflict" and pr == "part_conflict":
        reasons.append("type_and_part_conflict")
    if artifact:
        reasons.append("llm_artifact_possible")
    if photo_bad:
        reasons.append("photo_insufficient")
    # never auto-accept conflicts
    return "uncertain", reasons, needs_review, conflict


def _claim_from_cv_only(cv: dict[str, Any], *, photo: dict[str, Any], llm_available: bool, llm_damage_present: Any) -> dict[str, Any]:
    reasons = ["cv_only_evidence", "cv_not_removed_without_llm_confirmation"]
    needs_review = True
    needs_photos = False
    photo_bad = photo.get("photo_sufficient") is False or photo.get("image_quality") == "insufficient"
    if not llm_available:
        reasons.append("llm_unavailable")
    elif llm_damage_present == "no":
        reasons.append("llm_reported_no_damage_but_not_disproof")
    elif llm_damage_present == "uncertain" or photo_bad:
        reasons.append("llm_uncertain_or_photo_insufficient")
        needs_photos = True
    else:
        reasons.append("llm_did_not_report_matching_damage")
    if cv.get("mapping_status") in {"ambiguous", "unassigned"}:
        reasons.append("cv_mapping_needs_review")
    status = "probable" if cv.get("mapping_status") == "confirmed" and llm_available and llm_damage_present != "no" else "uncertain"
    # be conservative: cv_only never confirmed automatically
    if status == "confirmed":
        status = "probable"
        reasons.append("cv_only_cannot_be_auto_confirmed")
    return _make_claim(
        image_id=cv["image_id"],
        canonical_type=cv.get("damage_type_canonical"),
        part_group=cv.get("part_group"),
        side=cv.get("side", "unspecified"),
        supporting=[cv],
        conflicting=[],
        status=status,
        reasons=reasons,
        needs_review=needs_review,
        needs_additional_photos=needs_photos,
        conflict=False,
        photo=photo,
    )


def _claim_from_llm_only(llm: dict[str, Any], *, photo: dict[str, Any], cv_available: bool) -> dict[str, Any]:
    reasons = ["llm_only_evidence", "llm_only_not_auto_confirmed"]
    needs_photos = False
    photo_bad = photo.get("photo_sufficient") is False or photo.get("image_quality") == "insufficient"
    artifact = llm.get("artifact_likelihood") not in (None, "none")
    if not cv_available:
        reasons.append("cv_unavailable")
    else:
        reasons.append("not_found_by_cv_not_proof")
    if artifact:
        reasons.append("possible_artifact")
    if photo_bad:
        reasons.append("photo_insufficient")
        needs_photos = True
    if llm.get("certainty") == "uncertain":
        reasons.append("llm_uncertain")
    if not part_supported_by_cv(llm.get("part_group", "unknown")):
        reasons.append("part_not_supported_by_current_cv_model")
    status = "uncertain"
    return _make_claim(
        image_id=llm["image_id"],
        canonical_type=llm.get("damage_type_canonical"),
        part_group=llm.get("part_group"),
        side=llm.get("side", "unspecified"),
        supporting=[llm],
        conflicting=[],
        status=status,
        reasons=reasons,
        needs_review=True,
        needs_additional_photos=needs_photos,
        conflict=False,
        photo=photo,
    )


def _make_claim(*, image_id: str, canonical_type: str | None, part_group: str | None, side: str,
                supporting: list[dict[str, Any]], conflicting: list[dict[str, Any]], status: str,
                reasons: list[str], needs_review: bool, needs_additional_photos: bool, conflict: bool,
                photo: dict[str, Any]) -> dict[str, Any]:
    # Deterministic ID based on evidence IDs (no Python hash randomization).
    ev_ids = [e["evidence_id"] for e in (supporting + conflicting)]
    claim_id = f"{image_id}:claim:" + "_".join(ev_ids)[:180]
    cv_evs = [e for e in supporting + conflicting if e.get("source_type") == "cv_damage"]
    llm_evs = [e for e in supporting + conflicting if e.get("source_type") == "llm_damage"]
    bbox = None
    mask_present = False
    for e in cv_evs:
        if e.get("bbox_xyxy") and bbox is None:
            bbox = e.get("bbox_xyxy")
        if e.get("mask_present"):
            mask_present = True
    # never invent coords for llm-only
    repair_eligibility = "excluded_from_auto_estimate"
    if status == "confirmed":
        repair_eligibility = "eligible_for_preliminary_estimate"
    elif status in {"probable", "uncertain"}:
        repair_eligibility = "requires_user_confirmation"
    return {
        "claim_id": claim_id,
        "image_id": image_id,
        "canonical_type": canonical_type or "unknown",
        "part_group": part_group or "unknown",
        "side": side or "unspecified",
        "bbox_xyxy": bbox,
        "mask_present": mask_present,
        "status": status,
        "status_reasons": list(dict.fromkeys(reasons)),
        "needs_review": bool(needs_review or status != "confirmed"),
        "needs_additional_photos": bool(needs_additional_photos or photo.get("additional_views_recommended")),
        "recommended_views": list(photo.get("recommended_views") or []),
        "conflict": bool(conflict),
        "supporting_evidence_ids": [e["evidence_id"] for e in supporting],
        "conflicting_evidence_ids": [e["evidence_id"] for e in conflicting],
        "source_confidences": {
            "cv_confidence_uncalibrated": [e.get("confidence_uncalibrated") for e in cv_evs],
            "cv_mapping_confidence_uncalibrated": [e.get("mapping_confidence_uncalibrated") for e in cv_evs],
            "llm_certainty": [e.get("certainty") for e in llm_evs],
            "llm_visible_severity": [e.get("visible_severity") for e in llm_evs],
        },
        "provenance": {
            "cv_sources": [e.get("provenance") for e in cv_evs],
            "llm_sources": [e.get("provenance") for e in llm_evs],
            "engine_version": ENGINE_VERSION,
        },
        "evidence": {
            "cv": [e for e in supporting + conflicting if e.get("source_type") == "cv_damage"],
            "llm": [e for e in supporting + conflicting if e.get("source_type") == "llm_damage"],
        },
        "repair_eligibility": repair_eligibility,
        "repair_cost": None,
        "is_calibrated_probability": False,
    }


def fuse_evidence(row: dict[str, Any], llm_analysis: Any | None, *, provider: str | None = None,
                  model_id: str | None = None, mode: str = "B") -> dict[str, Any]:
    """Fuse one image's CV row and optional LLM analysis into claims."""
    image_id = row.get("image_id")
    cv_evidence = extract_cv_evidence(row)
    llm_evidence, photo = ([], {})
    cv_available = row is not None and (row.get("mapping") is not None or row.get("parts") is not None)
    llm_error = None
    llm_available = False
    if llm_analysis is not None:
        # Cache record may indicate failure
        if isinstance(llm_analysis, dict) and llm_analysis.get("ok") is False:
            llm_error = llm_analysis.get("error_kind") or llm_analysis.get("error") or "llm_error"
            llm_available = False
        else:
            unwrapped = unwrap_llm_payload(llm_analysis)
            if unwrapped is None:
                llm_available = False
                llm_error = "llm_payload_missing"
            else:
                llm_available = True
                llm_evidence, photo = extract_llm_evidence(unwrapped, image_id=image_id, provider=provider, model_id=model_id, mode=mode)

    used_llm: set[int] = set()
    claims: list[dict[str, Any]] = []

    # Pass 1: best one-to-one matches for compatible/non-conflicting pairs.
    for cv in cv_evidence:
        best = None
        for i, llm in enumerate(llm_evidence):
            if i in used_llm:
                continue
            tr = _type_relation(cv.get("damage_type_raw"), llm.get("damage_type_raw"))
            pr = _part_relation(cv.get("part_group", "unknown"), llm.get("part_group", "unknown"))
            # don't pair hard conflicts as "match"; handle later
            if tr == "type_conflict" and pr == "part_conflict":
                continue
            score = _match_score(tr, pr, llm)
            # require at least some signal: type match or same part
            if tr not in {"exact_type", "compatible_type"} and pr not in {"exact_part", "compatible_part"}:
                continue
            if best is None or score > best[0]:
                best = (score, i, tr, pr)
        if best is not None:
            score, i, tr, pr = best
            llm = llm_evidence[i]
            used_llm.add(i)
            status, reasons, needs_review, conflict = _status_for_match(tr, pr, cv, llm, photo)
            side = cv.get("side") if cv.get("side") != "unspecified" else llm.get("side", "unspecified")
            # prefer CV part for localization when conflict? no: keep CV part but mark conflict.
            part_group = cv.get("part_group") if pr != "part_conflict" else cv.get("part_group")
            if pr == "part_conflict":
                reasons.append(f"llm_part:{llm.get('part_group')}")
            claim = _make_claim(
                image_id=image_id,
                canonical_type=cv.get("damage_type_canonical") if tr != "type_conflict" else cv.get("damage_type_canonical"),
                part_group=part_group,
                side=side,
                supporting=[cv, llm] if not conflict else [cv],
                conflicting=[llm] if conflict else [],
                status=status,
                reasons=reasons,
                needs_review=needs_review,
                needs_additional_photos=bool(photo.get("additional_views_recommended")),
                conflict=conflict,
                photo=photo,
            )
            # For type conflict keep both raw types in reasons/evidence.
            if tr == "type_conflict":
                claim["status_reasons"].append(f"cv_type:{cv.get('damage_type_canonical')}")
                claim["status_reasons"].append(f"llm_type:{llm.get('damage_type_canonical')}")
            if pr == "part_conflict":
                claim["status_reasons"].append(f"cv_part:{cv.get('part_group')}")
                claim["status_reasons"].append(f"llm_part:{llm.get('part_group')}")
            claims.append(claim)

    # Pass 2: remaining CV findings -> cv_only (never removed)
    matched_cv_ids = {eid for c in claims for eid in c.get("supporting_evidence_ids", []) + c.get("conflicting_evidence_ids", [])}
    for cv in cv_evidence:
        if cv["evidence_id"] in matched_cv_ids:
            continue
        claims.append(_claim_from_cv_only(cv, photo=photo, llm_available=llm_available, llm_damage_present=photo.get("damage_present")))

    # Pass 3: remaining LLM findings -> llm_only (never auto-confirmed)
    for i, llm in enumerate(llm_evidence):
        if i in used_llm:
            continue
        # check if it was used as conflicting evidence
        if any(llm["evidence_id"] in c.get("conflicting_evidence_ids", []) for c in claims):
            continue
        claims.append(_claim_from_llm_only(llm, photo=photo, cv_available=cv_available))

    # Pass 4: if no CV and no LLM damages but LLM said yes/uncertain
    if not claims and llm_available:
        dp = photo.get("damage_present")
        if dp in {"yes", "uncertain"}:
            claims.append({
                "claim_id": f"{image_id}:claim:presence_only",
                "image_id": image_id,
                "canonical_type": "unknown",
                "part_group": "unknown",
                "side": "unspecified",
                "bbox_xyxy": None,
                "mask_present": False,
                "status": "uncertain",
                "status_reasons": ["llm_reported_damage_but_no_structured_damage_items", f"llm_damage_present:{dp}"],
                "needs_review": True,
                "needs_additional_photos": bool(photo.get("additional_views_recommended") or photo.get("photo_sufficient") is False),
                "recommended_views": list(photo.get("recommended_views") or []),
                "conflict": False,
                "supporting_evidence_ids": [],
                "conflicting_evidence_ids": [],
                "source_confidences": {},
                "provenance": {"engine_version": ENGINE_VERSION},
                "evidence": {"cv": [], "llm": []},
                "repair_eligibility": "requires_user_confirmation",
                "repair_cost": None,
                "is_calibrated_probability": False,
            })

    summary = {
        "image_id": image_id,
        "engine_version": ENGINE_VERSION,
        "mode": mode,
        "provider": provider,
        "model_id": model_id,
        "cv_available": cv_available,
        "llm_available": llm_available,
        "cv_evidence_count": len(cv_evidence),
        "llm_evidence_count": len(llm_evidence),
        "claims_total": len(claims),
        "status_counts": {},
        "conflict_count": sum(1 for c in claims if c.get("conflict")),
        "needs_review_count": sum(1 for c in claims if c.get("needs_review")),
        "needs_additional_photos": any(c.get("needs_additional_photos") for c in claims) or bool(photo.get("additional_views_recommended")),
        "eligible_for_preliminary_estimate": sum(1 for c in claims if c.get("repair_eligibility") == "eligible_for_preliminary_estimate"),
        "requires_user_confirmation": sum(1 for c in claims if c.get("repair_eligibility") == "requires_user_confirmation"),
        "excluded_from_auto_estimate": sum(1 for c in claims if c.get("repair_eligibility") == "excluded_from_auto_estimate"),
        "llm_damage_present": photo.get("damage_present"),
        "llm_photo_sufficient": photo.get("photo_sufficient"),
        "llm_uncertainty_level": photo.get("uncertainty_level"),
    }
    for c in claims:
        summary["status_counts"][c["status"]] = summary["status_counts"].get(c["status"], 0) + 1

    return {
        "image_id": image_id,
        "engine_version": ENGINE_VERSION,
        "photo_context": photo,
        "cv_evidence": cv_evidence,
        "llm_evidence": llm_evidence,
        "claims": claims,
        "summary": summary,
    }


def fused_claims_to_predictions(fusion_result: dict[str, Any], *, include_statuses: set[str] | None = None) -> list[dict[str, Any]]:
    """Convert fused claims into benchmark prediction records.

    include_statuses defaults to all claims (including uncertain) so metrics can
    show recall/precision tradeoffs; callers can filter to confirmed/probable.
    """
    allowed = include_statuses
    out = []
    for c in fusion_result.get("claims") or []:
        if allowed is not None and c.get("status") not in allowed:
            continue
        out.append({
            "source": "evidence_fusion",
            "claim_id": c.get("claim_id"),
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
        })
    return out


__all__ = [
    "ENGINE_VERSION",
    "PART_CATALOG",
    "extract_cv_evidence",
    "extract_llm_evidence",
    "fuse_evidence",
    "fused_claims_to_predictions",
    "infer_side",
    "normalize_part_group_p08",
    "part_supported_by_cv",
]
