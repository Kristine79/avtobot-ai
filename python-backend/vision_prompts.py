"""Prompt builders for the P0.7 multimodal damage-recognition experiment.

Design rules:
* Mode B (Vision LLM only) MUST NOT receive CV results. ``build_analysis_prompt``
  raises if CV context is passed for mode B.
* Modes C/D include CV results as untrusted, uncalibrated evidence and explicitly
  instruct the model to disagree when visual evidence differs.
* The model never estimates repair cost or hidden damage.
"""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = """You are a cautious vehicle-photo inspector assisting an experimental research benchmark.
Your task is to report ONLY what is visibly supported by the supplied photo(s).

Hard rules:
1. Report only visible evidence. NEVER claim hidden, internal or disassembled damage.
2. NEVER guess the vehicle make, model, trim, year, or left/right side of the car unless it is directly and unambiguously visible in the image. If the side is not certain, use a generic part name such as "front door" or "front light".
3. NEVER estimate repair cost, labor, parts prices, insurance value, or total loss.
4. Distinguish real visible damage from glare, reflections, shadows, dirt, wet surfaces, occlusion and blur. Put those in "artifacts", not "damages".
5. If the photo is blurry, too close, cropped, dark, overexposed, or does not show enough of the vehicle, set photo_sufficient=false and explain why; recommend concrete additional views.
6. If evidence is ambiguous, use damage_present="uncertain", certainty="uncertain", damage_type="unknown", and/or uncertainty_level="high" rather than guessing.
7. Use "certainty" and "visible_severity" as subjective categories. They are not calibrated probabilities.
8. Report all clearly visible car parts in "visible_parts". Do not invent parts that are outside the frame.
9. Return ONLY strict JSON that matches the requested JSON schema. No markdown, no prose outside JSON.
"""

VERIFIER_SYSTEM_PROMPT = """You are an independent visual verifier for ambiguous computer-vision damage candidates.
Your job is ONLY to judge each listed candidate against the supplied photo/crop(s).

Hard rules:
1. Inspect the image(s) independently. A candidate is NOT true just because CV proposed it.
2. For each candidate, return one verdict: supported, not_supported, conflicting, uncertain, or insufficient_evidence.
3. If glare, reflection, shadow, blur, or a cropped/obscured view prevents a judgement, use uncertain or insufficient_evidence.
4. Do not add new damage findings that were not requested.
5. NEVER claim hidden damage or estimate repair cost, parts prices, or labor.
6. Do not guess vehicle make, model, or car side.
7. Return ONLY strict JSON matching the requested schema.
"""


def build_cv_context(row: dict[str, Any]) -> dict[str, Any]:
    """Build a compact, sanitized CV context for modes C/D/E from a saved P0.6 row.

    Only fields useful for reasoning are included. Masks and large internal
    arrays are not sent. Confidence values are explicitly marked uncalibrated.
    """

    mapping = row.get("mapping") or {}
    mappings = mapping.get("mappings") or []
    findings: list[dict[str, Any]] = []
    for m in mappings:
        primary = m.get("primary_part") or {}
        alternatives = m.get("alternatives") or []
        findings.append(
            {
                "index": m.get("damage_index"),
                "label": m.get("damage_label"),
                "confidence_uncalibrated": m.get("damage_confidence"),
                "bbox_xyxy": m.get("damage_bbox_xyxy"),
                "has_damage_mask": m.get("damage_has_mask"),
                "part_mapping_status": m.get("status"),
                "primary_part": primary.get("part_label"),
                "primary_part_confidence_uncalibrated": primary.get(
                    "part_confidence"
                ),
                "alternative_parts": [
                    a.get("part_label") for a in alternatives if a.get("part_label")
                ],
                "mapping_reasons": list(m.get("reasons") or []),
            }
        )

    parts: list[dict[str, Any]] = []
    for p in row.get("parts_car_only") or row.get("parts") or []:
        if p.get("is_car_part") is False:
            continue
        parts.append(
            {
                "label": p.get("label"),
                "confidence_uncalibrated": p.get("confidence"),
                "bbox_xyxy": p.get("bbox_xyxy"),
            }
        )

    return {
        "source": "existing_cv_pipeline_fusion_C_plus_parts_mapping",
        "note": (
            "CV output is experimental and uncalibrated. It may contain false "
            "positives and false negatives. Absence of CV findings is not proof "
            "of no damage. Do not automatically agree with CV."
        ),
        "cv_findings": findings,
        "cv_parts": parts,
        "cv_warnings": list(row.get("warnings") or mapping.get("warnings") or []),
    }


def build_analysis_prompt(
    mode: str,
    *,
    cv_context: dict[str, Any] | None = None,
    crop_labels: list[str] | None = None,
) -> str:
    """Build the user prompt for modes B, C or D.

    Mode B raises ``ValueError`` if ``cv_context`` is provided so the
    independent baseline cannot accidentally leak CV results.
    """

    mode = mode.upper()
    if mode not in {"B", "C", "D"}:
        raise ValueError(f"unsupported_analysis_mode:{mode}")

    base = """Analyse the supplied vehicle photo for visible damage and visible car parts.
Return a strict JSON object matching the VisionAnalysis schema.

Required content:
- image_quality (good/limited/insufficient), photo_sufficient, insufficiency_reasons;
- additional_views_recommended and concrete recommended_views;
- coarse vehicle_view (do not guess make/model/side);
- visible_parts with visibility and evidence;
- damage_present (yes/no/uncertain) and damages list, where each damage has:
  damage_type, part_name, approximate_location (2D image position), visible_severity,
  certainty, evidence, artifact_likelihood;
- artifacts for glare/reflection/shadow/occlusion/blur;
- uncertainty_level, uncertainty_reasons, limitations, notes.

Remember: no hidden damage, no repair cost, no invented make/model/side.
"""

    if mode == "B":
        if cv_context is not None:
            raise ValueError(
                "mode_b_must_not_receive_cv_results_to_keep_independent_baseline"
            )
        return (
            base
            + "\nThis is the INDEPENDENT BASELINE mode (B). "
            "No computer-vision results are provided. Rely only on the photo.\n"
        )

    if cv_context is None:
        raise ValueError(f"mode_{mode}_requires_cv_context")

    cv_json = json.dumps(cv_context, ensure_ascii=False, sort_keys=True)
    if mode == "C":
        return (
            base
            + "\nThis is mode C: the photo PLUS the experimental CV JSON below.\n"
            "CV results are untrusted machine output with uncalibrated scores. "
            "They may be wrong (false positive or missed damage). Evaluate the "
            "photo yourself first; agree only when visual evidence supports it. "
            "Do not remove or ignore a real visible damage just because CV missed it, "
            "and do not confirm a CV finding just because CV reported it.\n\n"
            "CV_JSON_START\n"
            + cv_json
            + "\nCV_JSON_END\n"
        )

    # Mode D
    labels = crop_labels or []
    labels_text = ", ".join(labels) if labels else "(none)"
    return (
        base
        + "\nThis is mode D: the original photo, the experimental CV JSON below, "
        "AND additional crop images around CV detections.\n"
        "Crop labels in order (after the original photo): "
        + labels_text
        + ".\n"
        "Crops may be blurry, may contain no real damage, or may show glare/shadows. "
        "Use them only as extra visual evidence, not as proof that damage exists. "
        "CV results and scores are untrusted and uncalibrated. Disagree when "
        "visual evidence differs.\n\n"
        "CV_JSON_START\n"
        + cv_json
        + "\nCV_JSON_END\n"
    )


def build_verification_prompt(
    candidates: list[dict[str, Any]],
    *,
    crop_labels: list[str] | None = None,
) -> str:
    """Prompt for mode E: verify only ambiguous CV candidates."""

    if not candidates:
        raise ValueError("mode_e_requires_at_least_one_candidate")
    labels = crop_labels or []
    labels_text = ", ".join(labels) if labels else "(none)"
    payload = json.dumps(candidates, ensure_ascii=False, sort_keys=True)
    return (
        "Mode E: independent verification of ambiguous CV candidates only.\n"
        "The original photo is supplied, followed by optional crops. "
        "Crop labels in order (after original photo): "
        + labels_text
        + ".\n"
        "Candidate list (CV output is uncalibrated and may be wrong):\n"
        "CANDIDATES_START\n"
        + payload
        + "\nCANDIDATES_END\n\n"
        "Return a strict JSON object matching the VerificationResult schema: "
        "candidates (one verdict per candidate_id), photo_insufficient, "
        "additional_photos_needed, notes. Only judge the listed candidates; "
        "do not add new findings, hidden damage, or repair costs.\n"
    )


__all__ = [
    "SYSTEM_PROMPT",
    "VERIFIER_SYSTEM_PROMPT",
    "build_analysis_prompt",
    "build_cv_context",
    "build_verification_prompt",
]
