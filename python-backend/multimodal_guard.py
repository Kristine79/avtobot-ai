"""Experimental hallucination guard and CV <-> Vision LLM matching (P0.7).

Important limits:
* Agreement between CV and a VLM is NOT proof of correctness.
* CV findings are NEVER deleted automatically because the LLM did not confirm them.
* Every relationship keeps provenance of both sides.
* Certainty/confidence values are NOT calibrated probabilities.
"""

from __future__ import annotations

import re
from typing import Any

DAMAGE_TYPE_SYNONYMS: dict[str, str] = {
    "scratches": "scratch",
    "scrape": "scratch",
    "scraped": "scratch",
    "scuff": "scratch",
    "scratch": "scratch",
    "dents": "dent",
    "dented": "dent",
    "dent": "dent",
    "deformation": "dent",
    "deformed": "dent",
    "cracks": "crack",
    "cracked": "crack",
    "crack": "crack",
    "glass": "glass_shatter",
    "glass_shatter": "glass_shatter",
    "shattered_glass": "glass_shatter",
    "broken_glass": "glass_shatter",
    "shattered": "glass_shatter",
    "lamp": "lamp_broken",
    "broken_lamp": "lamp_broken",
    "lamp_broken": "lamp_broken",
    "broken_light": "lamp_broken",
    "headlight_broken": "lamp_broken",
    "taillight_broken": "lamp_broken",
    "tire": "tire_flat",
    "tyre": "tire_flat",
    "flat_tire": "tire_flat",
    "flat_tyre": "tire_flat",
    "tire_flat": "tire_flat",
    "breakage": "breakage",
    "broken": "breakage",
    "damaged": "breakage",
    "crushed": "crushed",
    "crumpled": "crushed",
    "collapsed": "crushed",
    "paint_damage": "paint_damage",
    "paint": "paint_damage",
    "chipping": "paint_damage",
    "unknown": "unknown",
    "other": "unknown",
}

TYPE_COMPATIBILITY: set[frozenset[str]] = {
    frozenset({"scratch", "paint_damage"}),
    frozenset({"dent", "crushed"}),
    frozenset({"breakage", "crushed"}),
    frozenset({"lamp_broken", "glass_shatter"}),
}

CV_PART_TO_GROUP: dict[str, str] = {
    "front_bumper": "front_bumper",
    "back_bumper": "back_bumper",
    "hood": "hood",
    "front_glass": "front_glass",
    "back_glass": "back_glass",
    "front_light": "front_light",
    "front_left_light": "front_light",
    "front_right_light": "front_light",
    "back_light": "back_light",
    "back_left_light": "back_light",
    "back_right_light": "back_light",
    "front_door": "front_door",
    "front_left_door": "front_door",
    "front_right_door": "front_door",
    "back_door": "back_door",
    "back_left_door": "back_door",
    "back_right_door": "back_door",
    "left_mirror": "mirror",
    "right_mirror": "mirror",
    "wheel": "wheel",
    "trunk": "trunk_or_tailgate",
    "tailgate": "trunk_or_tailgate",
}

GROUP_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("front_bumper", ("front bumper", "передний бампер", "переднего бампера", "бампер спереди")),
    ("back_bumper", ("rear bumper", "back bumper", "задний бампер", "заднего бампера", "бампер сзади")),
    ("hood", ("hood", "bonnet", "капот", "капота")),
    ("front_glass", ("windshield", "front glass", "лобовое", "лобовое стекло", "переднее стекло")),
    ("back_glass", ("rear glass", "back glass", "rear window", "заднее стекло", "заднего стекла")),
    ("front_light", ("front light", "headlight", "headlamp", "front lamp", "фара", "фары", "блок-фара", "передняя фара")),
    ("back_light", ("rear light", "back light", "taillight", "tail light", "tail lamp", "rear lamp", "back lamp", "задний фонарь", "задняя фара", "фонарь", "стоп-сигнал")),
    ("front_door", ("front door", "передняя дверь", "передней двери")),
    ("back_door", ("rear door", "back door", "задняя дверь", "задней двери")),
    ("trunk_or_tailgate", ("trunk", "tailgate", "багажник", "крышка багажника", "дверь багажника")),
    ("mirror", ("mirror", "зеркало", "боковое зеркало")),
    ("wheel", ("wheel", "tire", "tyre", "колесо", "шина")),
    ("roof", ("roof", "крыша")),
    ("fender", ("fender", "wing", "крыло", "крыла")),
]


def normalize_damage_type(value: Any) -> str:
    if value is None:
        return "unknown"
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    text = re.sub(r"_+", "_", text)
    if text in DAMAGE_TYPE_SYNONYMS:
        return DAMAGE_TYPE_SYNONYMS[text]
    for key, canonical in DAMAGE_TYPE_SYNONYMS.items():
        if key and key in text:
            return canonical
    return "unknown"


def normalize_cv_part(value: Any) -> str:
    if value is None:
        return "unknown"
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return CV_PART_TO_GROUP.get(text, "unknown")


def part_groups_from_text(value: Any) -> set[str]:
    if value is None:
        return {"unknown"}
    text = str(value).strip().lower().replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    if not text:
        return {"unknown"}
    has_front = bool(re.search(r"\b(front|fore|передн\w*)\b", text))
    has_rear = bool(re.search(r"\b(rear|back|задн\w*)\b", text))

    # Windshield/rear window special terms (checked before generic rear/glass).
    if re.search(r"\b(rear|back)\s+window\b", text):
        return {"back_glass"}
    if re.search(r"\b(windshield|лобов\w*)\b", text):
        return {"back_glass"} if has_rear and not has_front else {"front_glass"}
    if re.search(r"\b(headlights?|headlamps?)\b", text):
        return {"front_light"}
    if re.search(r"\b(tail\s*lights?|tail\s*lamps?)\b", text):
        return {"back_light"}

    groups: set[str] = set()
    if re.search(r"\b(hood|bonnet|капот\w*)\b", text):
        groups.add("hood")
    if re.search(r"\b(fender|wing|крыл\w*)\b", text):
        groups.add("fender")
    if re.search(r"\b(mirror|зеркал\w*)\b", text):
        groups.add("mirror")
    if re.search(r"\b(wheel|tire|tyre|колес\w*|шин\w*)\b", text):
        groups.add("wheel")
    if re.search(r"\b(trunk|tailgate|багажник\w*)\b", text):
        groups.add("trunk_or_tailgate")
    if re.search(r"\b(roof|крыш\w*)\b", text):
        groups.add("roof")
    if re.search(r"\b(bumper|бампер\w*)\b", text):
        if has_front and not has_rear:
            groups.add("front_bumper")
        elif has_rear and not has_front:
            groups.add("back_bumper")
        else:
            groups.update({"front_bumper", "back_bumper"})
    if re.search(r"\b(door|двер\w*)\b", text):
        if has_front and not has_rear:
            groups.add("front_door")
        elif has_rear and not has_front:
            groups.add("back_door")
        else:
            groups.update({"front_door", "back_door"})
    if re.search(r"\b(glass|стекл\w*)\b", text):
        if has_front and not has_rear:
            groups.add("front_glass")
        elif has_rear and not has_front:
            groups.add("back_glass")
        else:
            groups.update({"front_glass", "back_glass"})
    if re.search(r"\b(lights?|lamps?|фары|фара|фонар\w*)\b", text):
        if has_front and not has_rear:
            groups.add("front_light")
        elif has_rear and not has_front:
            groups.add("back_light")
        else:
            groups.update({"front_light", "back_light"})
    if groups:
        return groups
    # Unknown free-text phrase: keep 'unknown' rather than inventing a part.
    return {"unknown"}


def types_match(cv_type: Any, llm_type: Any) -> str:
    a = normalize_damage_type(cv_type)
    b = normalize_damage_type(llm_type)
    if a == "unknown" or b == "unknown":
        return "unknown_type"
    if a == b:
        return "exact_type"
    if frozenset({a, b}) in TYPE_COMPATIBILITY:
        return "compatible_type"
    return "type_conflict"


def parts_match(cv_part: Any, llm_part: Any) -> str:
    cv_group = normalize_cv_part(cv_part)
    llm_groups = part_groups_from_text(llm_part)
    if cv_group == "unknown" or llm_groups == {"unknown"}:
        return "unknown_part"
    if cv_group in llm_groups:
        return "exact_part"
    # generic LLM group (e.g. "door") handled by groups set already
    return "part_conflict"


def extract_cv_findings(row: dict[str, Any]) -> list[dict[str, Any]]:
    mapping = row.get("mapping") or {}
    findings: list[dict[str, Any]] = []
    for m in mapping.get("mappings") or []:
        primary = m.get("primary_part") or {}
        damage_label = m.get("damage_label")
        primary_part = primary.get("part_label")
        findings.append(
            {
                "index": m.get("damage_index"),
                "label": damage_label,
                "canonical_type": normalize_damage_type(damage_label),
                "confidence_uncalibrated": m.get("damage_confidence"),
                "bbox_xyxy": m.get("damage_bbox_xyxy"),
                "mapping_status": m.get("status"),
                "mapping_confidence_uncalibrated": m.get("mapping_confidence"),
                "primary_part": primary_part,
                "primary_part_group": normalize_cv_part(primary_part),
                "alternative_parts": [
                    a.get("part_label") for a in (m.get("alternatives") or [])
                ],
                "has_damage_mask": m.get("damage_has_mask"),
                "reasons": list(m.get("reasons") or []),
            }
        )
    return findings


def extract_llm_damages(analysis: Any) -> list[dict[str, Any]]:
    if analysis is None:
        return []
    if hasattr(analysis, "model_dump"):
        data = analysis.model_dump()
    elif isinstance(analysis, dict):
        data = analysis
    else:
        return []
    out: list[dict[str, Any]] = []
    for idx, d in enumerate(data.get("damages") or []):
        out.append(
            {
                "index": idx,
                "damage_type": d.get("damage_type"),
                "canonical_type": normalize_damage_type(d.get("damage_type")),
                "part_name": d.get("part_name"),
                "part_groups": sorted(part_groups_from_text(d.get("part_name"))),
                "approximate_location": d.get("approximate_location"),
                "visible_severity": d.get("visible_severity"),
                "certainty": d.get("certainty"),
                "evidence": d.get("evidence"),
                "artifact_likelihood": d.get("artifact_likelihood", "none"),
                "_raw": d,
            }
        )
    return out


def match_cv_and_llm(
    row: dict[str, Any],
    analysis: Any,
    *,
    mode: str,
    provider: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Match CV findings and VLM findings, keeping provenance and all CV results.

    Returns a relationship summary and per-item status. Never removes CV findings.
    """

    cv_findings = extract_cv_findings(row)
    llm_damages = extract_llm_damages(analysis)
    analysis_data = (
        analysis.model_dump()
        if hasattr(analysis, "model_dump")
        else (analysis if isinstance(analysis, dict) else {})
    )
    cv_prov = {
        "source": "cv_pipeline",
        "pipeline": row.get("fusion_strategy"),
        "image_id": row.get("image_id"),
    }
    vlm_prov = {
        "source": "vision_llm",
        "provider": provider,
        "model_id": model_id,
        "mode": mode,
    }

    used_llm: set[int] = set()
    relationships: list[dict[str, Any]] = []
    matched_cv: set[int] = set()

    # First pass: exact/compatible matches (type and part).
    for cv_idx, cv in enumerate(cv_findings):
        best: tuple[int, int, str, str] | None = None
        for llm_idx, llm in enumerate(llm_damages):
            if llm_idx in used_llm:
                continue
            tm = types_match(cv["label"], llm["damage_type"])
            pm = parts_match(cv["primary_part"], llm["part_name"])
            if tm == "unknown_type" or tm == "type_conflict":
                continue
            if pm == "part_conflict":
                continue
            score = 0
            if tm == "exact_type":
                score += 2
            elif tm == "compatible_type":
                score += 1
            if pm == "exact_part":
                score += 2
            elif pm == "unknown_part":
                score += 1
            if llm.get("certainty") in {"certain", "probable"}:
                score += 1
            if best is None or score > best[0]:
                best = (score, llm_idx, tm, pm)
        if best is not None and best[0] >= 2:
            _, llm_idx, tm, pm = best
            used_llm.add(llm_idx)
            matched_cv.add(cv_idx)
            llm = llm_damages[llm_idx]
            if llm.get("certainty") == "uncertain":
                status = "agreed_but_llm_uncertain"
            elif pm == "unknown_part":
                status = "agreed_type_only_part_unknown"
            elif tm == "compatible_type":
                status = "agreed_compatible_type"
            else:
                status = "agreed_exact_type"
            relationships.append(
                {
                    "relationship": status,
                    "cv": cv,
                    "vlm": {k: v for k, v in llm.items() if k != "_raw"},
                    "provenance": {"cv": cv_prov, "vlm": vlm_prov},
                    "reasons": [tm, pm],
                    "is_calibrated_probability": False,
                }
            )

    # Same-part type conflicts (unmatched by agreement).
    for cv_idx, cv in enumerate(cv_findings):
        if cv_idx in matched_cv:
            continue
        for llm_idx, llm in enumerate(llm_damages):
            if llm_idx in used_llm:
                continue
            pm = parts_match(cv["primary_part"], llm["part_name"])
            tm = types_match(cv["label"], llm["damage_type"])
            if pm == "exact_part" and tm == "type_conflict":
                used_llm.add(llm_idx)
                relationships.append(
                    {
                        "relationship": "conflicting_damage_type_same_part",
                        "cv": cv,
                        "vlm": {k: v for k, v in llm.items() if k != "_raw"},
                        "provenance": {"cv": cv_prov, "vlm": vlm_prov},
                        "reasons": ["same_part_different_damage_type", tm, pm],
                        "is_calibrated_probability": False,
                    }
                )
                break

    # CV findings not matched to any LLM damage.
    photo_insufficient = bool(
        analysis_data.get("photo_sufficient") is False
        or analysis_data.get("image_quality") == "insufficient"
    )
    llm_uncertain_image = analysis_data.get("damage_present") == "uncertain"
    additional_views = bool(analysis_data.get("additional_views_recommended") is True)
    for cv_idx, cv in enumerate(cv_findings):
        if cv_idx in matched_cv:
            continue
        already_conflict = any(
            r["cv"] is not None
            and r["cv"].get("index") == cv.get("index")
            and r["relationship"] == "conflicting_damage_type_same_part"
            for r in relationships
        )
        if already_conflict:
            continue
        if photo_insufficient or llm_uncertain_image:
            rel = "cv_only_llm_uncertain_or_insufficient"
        else:
            rel = "cv_only_unconfirmed_by_llm"
        relationships.append(
            {
                "relationship": rel,
                "cv": cv,
                "vlm": None,
                "provenance": {"cv": cv_prov, "vlm": vlm_prov},
                "reasons": ["cv_finding_retained", "not_confirmed_is_not_disproof"],
                "is_calibrated_probability": False,
            }
        )

    # LLM findings not matched to any CV finding.
    for llm_idx, llm in enumerate(llm_damages):
        if llm_idx in used_llm:
            continue
        if llm.get("artifact_likelihood") not in (None, "none"):
            rel = "llm_only_possible_artifact"
        elif llm.get("certainty") == "uncertain":
            rel = "llm_only_uncertain"
        else:
            rel = "llm_only_not_found_by_cv"
        relationships.append(
            {
                "relationship": rel,
                "cv": None,
                "vlm": {k: v for k, v in llm.items() if k != "_raw"},
                "provenance": {"cv": cv_prov, "vlm": vlm_prov},
                "reasons": ["not_in_cv_is_not_proof_of_hallucination"],
                "is_calibrated_probability": False,
            }
        )

    cv_positive = len(cv_findings) > 0
    damage_present = analysis_data.get("damage_present")
    if photo_insufficient or damage_present == "uncertain":
        image_relation = "uncertain_or_insufficient_photo"
    elif cv_positive and damage_present == "no":
        image_relation = "conflict_presence_cv_positive_llm_negative"
    elif not cv_positive and damage_present == "yes":
        image_relation = "conflict_presence_cv_negative_llm_positive"
    elif cv_positive and damage_present == "yes":
        image_relation = "both_positive"
    else:
        image_relation = "both_negative_absence_not_proof"

    def _count_rels(prefix: str) -> int:
        return sum(1 for r in relationships if r["relationship"].startswith(prefix))

    summary = {
        "image_relation": image_relation,
        "cv_findings_count": len(cv_findings),
        "llm_damages_count": len(llm_damages),
        "agreement_count": sum(
            1 for r in relationships if r["relationship"].startswith("agreed")
        ),
        "conflict_count": sum(
            1
            for r in relationships
            if r["relationship"] == "conflicting_damage_type_same_part"
            or r["relationship"].startswith("conflict_presence")
        ),
        "cv_only_count": _count_rels("cv_only"),
        "llm_only_count": _count_rels("llm_only"),
        "uncertain_llm_count": sum(
            1
            for r in relationships
            if "uncertain" in r["relationship"]
        ),
        "needs_additional_photo": bool(
            additional_views or photo_insufficient or damage_present == "uncertain"
        ),
        "cv_findings_removed": 0,
        "cv_findings_retained": len(cv_findings),
    }
    warnings = [
        "agreement_between_models_is_not_proof_of_correctness",
        "cv_findings_are_never_auto_removed",
        "model_certainty_and_scores_are_not_calibrated_probabilities",
    ]
    if additional_views or photo_insufficient:
        warnings.append("additional_photo_recommended")
    if summary["conflict_count"]:
        warnings.append("cv_vlm_conflict_requires_review")
    if summary["llm_only_count"]:
        warnings.append("llm_only_findings_require_review")

    return {
        "mode": mode,
        "provider": provider,
        "model_id": model_id,
        "image_id": row.get("image_id"),
        "provenance": {"cv": cv_prov, "vlm": vlm_prov},
        "summary": summary,
        "warnings": warnings,
        "relationships": relationships,
        "cv_findings_original": cv_findings,
        "cv_findings_retained": cv_findings,
        "cv_findings_removed": [],
        "llm_damages_original": [
            {k: v for k, v in d.items() if k != "_raw"} for d in llm_damages
        ],
        "is_calibrated_probability": False,
    }


def select_ambiguous_candidates(
    row: dict[str, Any], *, mapping_confidence_threshold: float = 0.55
) -> list[dict[str, Any]]:
    """Select only ambiguous/unconfirmed CV candidates for mode E.

    Gate (experimental, not calibrated): mapping status is ambiguous/unassigned,
    or mapping_confidence < threshold, or reasons mention overlap/spans.
    """

    candidates: list[dict[str, Any]] = []
    mapping = row.get("mapping") or {}
    mappings = mapping.get("mappings") or []
    for m in mappings:
        status = m.get("status")
        conf = m.get("mapping_confidence")
        reasons = list(m.get("reasons") or [])
        primary = m.get("primary_part") or {}
        ambiguous = (
            status in {"ambiguous", "unassigned"}
            or (isinstance(conf, (int, float)) and conf < mapping_confidence_threshold)
            or any(
                r in {
                    "damage_spans_multiple_parts",
                    "part_mask_overlap_suspect",
                    "weak_overlap_needs_review",
                    "bbox_only_cannot_confirm_part",
                }
                or r.startswith("part_mask_overlaps_another_part")
                or "bbox_only" in r
                for r in reasons
            )
        )
        if not ambiguous:
            continue
        idx = m.get("damage_index")
        candidates.append(
            {
                "candidate_id": f"c{idx}",
                "cv_finding_index": idx,
                "cv_label": m.get("damage_label"),
                "cv_confidence_uncalibrated": m.get("damage_confidence"),
                "bbox_xyxy": m.get("damage_bbox_xyxy"),
                "mapping_status": status,
                "mapping_confidence_uncalibrated": conf,
                "primary_part": primary.get("part_label"),
                "alternative_parts": [
                    a.get("part_label") for a in (m.get("alternatives") or [])
                ],
                "reasons": reasons,
                "provenance": {
                    "source": "cv_pipeline",
                    "image_id": row.get("image_id"),
                    "damage_index": idx,
                },
            }
        )
    return candidates


def apply_verification_verdicts(
    candidates: list[dict[str, Any]],
    verification: Any,
    *,
    provider: str | None = None,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Attach mode E verifier verdicts to CV candidates without deleting CV output."""

    if hasattr(verification, "model_dump"):
        vdata = verification.model_dump()
    elif isinstance(verification, dict):
        vdata = verification
    else:
        vdata = {}
    verdicts = {v.get("candidate_id"): v for v in vdata.get("candidates") or []}
    candidate_ids = [c["candidate_id"] for c in candidates]
    missing = [cid for cid in candidate_ids if cid not in verdicts]
    extra = [cid for cid in verdicts if cid not in candidate_ids]
    merged: list[dict[str, Any]] = []
    for c in candidates:
        verdict = verdicts.get(c["candidate_id"])
        merged.append(
            {
                "candidate": c,
                "verdict": verdict,
                "provenance": {
                    "cv": c.get("provenance"),
                    "vlm": {
                        "source": "vision_llm_verifier",
                        "provider": provider,
                        "model_id": model_id,
                        "mode": "E",
                    },
                },
                "cv_candidate_removed": False,
                "note": (
                    "verdict_is_not_ground_truth_and_never_auto_deletes_cv_candidate"
                ),
            }
        )
    return {
        "candidates": merged,
        "missing_verdicts": missing,
        "extra_verdicts": extra,
        "all_candidates_answered": not missing and not extra,
        "photo_insufficient": bool(vdata.get("photo_insufficient")),
        "additional_photos_needed": bool(vdata.get("additional_photos_needed")),
        "notes": list(vdata.get("notes") or []),
        "warnings": [
            "verification_verdicts_are_not_ground_truth",
            "cv_candidates_never_auto_removed",
        ],
        "cv_candidates_original_count": len(candidates),
        "cv_candidates_removed_count": 0,
    }


__all__ = [
    "DAMAGE_TYPE_SYNONYMS",
    "TYPE_COMPATIBILITY",
    "apply_verification_verdicts",
    "extract_cv_findings",
    "extract_llm_damages",
    "match_cv_and_llm",
    "normalize_cv_part",
    "normalize_damage_type",
    "part_groups_from_text",
    "parts_match",
    "select_ambiguous_candidates",
    "types_match",
]
