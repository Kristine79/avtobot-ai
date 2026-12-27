import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from pydantic import ValidationError

import multimodal_benchmark as bench
from multimodal_guard import (
    apply_verification_verdicts,
    match_cv_and_llm,
    normalize_damage_type,
    part_groups_from_text,
    select_ambiguous_candidates,
)
from vision_llm_providers import (
    GEMINI_FREE_MODELS,
    OPENROUTER_FREE_VISION_MODELS,
    GeminiVisionProvider,
    ImagePreparationError,
    OfflineMockProvider,
    OpenRouterVisionProvider,
    PaidModelNotAllowedError,
    ProviderConfigurationError,
    ProviderRequestError,
    RateLimiter,
    TransportFailure,
    TransportResponse,
    VisionLLMProvider,
    create_provider,
    prepare_crop,
    prepare_image,
    resolve_api_key,
)
from vision_llm_schemas import VerificationResult, VisionAnalysis
from vision_prompts import (
    build_analysis_prompt,
    build_cv_context,
    build_verification_prompt,
)


def make_image(width=2000, height=1200, color=(120, 130, 140)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="JPEG")
    return buf.getvalue()


def valid_analysis_dict(**overrides):
    base = {
        "schema_version": "p07.vision.v1",
        "image_quality": "good",
        "photo_sufficient": True,
        "insufficiency_reasons": [],
        "additional_views_recommended": False,
        "recommended_views": [],
        "vehicle_view": "front_three_quarter",
        "visible_parts": [
            {
                "part_name": "front bumper",
                "visibility": "clear",
                "evidence": "visible lower front of car",
            }
        ],
        "damage_present": "yes",
        "damages": [
            {
                "damage_type": "scratch",
                "part_name": "front bumper",
                "approximate_location": "lower left of image",
                "visible_severity": "moderate",
                "certainty": "probable",
                "evidence": "light-colored scrape line",
                "artifact_likelihood": "none",
            }
        ],
        "artifacts": [],
        "uncertainty_level": "low",
        "uncertainty_reasons": [],
        "limitations": ["hidden damage not assessed"],
        "notes": [],
    }
    base.update(overrides)
    return base


def valid_verification_dict(candidate_ids):
    return {
        "schema_version": "p07.verify.v1",
        "candidates": [
            {
                "candidate_id": cid,
                "verdict": "uncertain",
                "evidence_quality": "partial",
                "reasoning": "crop shows possible scratch but glare interferes",
            }
            for cid in candidate_ids
        ],
        "photo_insufficient": False,
        "additional_photos_needed": True,
        "notes": ["additional close-up recommended"],
    }


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "payload": json.loads(body.decode("utf-8")),
                "timeout": timeout,
            }
        )
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def http_json(payload, status=200, headers=None):
    return TransportResponse(
        status_code=status,
        body=json.dumps(payload).encode("utf-8"),
        headers=headers or {"Content-Type": "application/json"},
    )


def gemini_response(analysis_dict, *, model="gemini-3.5-flash-lite"):
    return http_json(
        {
            "candidates": [
                {
                    "content": {"parts": [{"text": json.dumps(analysis_dict)}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 100,
                "candidatesTokenCount": 40,
                "thoughtsTokenCount": 10,
                "totalTokenCount": 150,
            },
            "modelVersion": model,
        }
    )


def openrouter_response(content, *, model="google/gemma-4-31b-it:free"):
    return http_json(
        {
            "model": model,
            "choices": [
                {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 90, "completion_tokens": 30, "total_tokens": 120},
        }
    )


def test_vision_analysis_schema_consistency_and_no_cost_or_extra_fields():
    analysis = VisionAnalysis.model_validate(valid_analysis_dict())
    assert analysis.damage_present == "yes"
    assert len(analysis.damages) == 1
    with pytest.raises(ValidationError, match="damage_present_yes_requires_damages"):
        VisionAnalysis.model_validate(valid_analysis_dict(damages=[]))
    with pytest.raises(ValidationError, match="damage_present_no_with_damages"):
        VisionAnalysis.model_validate(valid_analysis_dict(damage_present="no"))
    with pytest.raises(ValidationError, match="additional_views_requires_recommended_views"):
        VisionAnalysis.model_validate(
            valid_analysis_dict(additional_views_recommended=True, recommended_views=[])
        )
    with pytest.raises(ValidationError, match="insufficient_photo_requires_reasons"):
        VisionAnalysis.model_validate(
            valid_analysis_dict(photo_sufficient=False, insufficiency_reasons=[])
        )
    with pytest.raises(ValidationError):
        VisionAnalysis.model_validate(valid_analysis_dict(repair_cost=100))
    # No repair_cost field in schema at all.
    assert "repair_cost" not in VisionAnalysis.model_json_schema()["properties"]
    assert "repair_cost" not in VerificationResult.model_json_schema()["properties"]


def test_prompts_mode_b_never_receives_cv_and_c_d_do():
    ctx = {
        "cv_findings": [{"label": "dent", "primary_part": "hood", "confidence_uncalibrated": 0.53}],
        "cv_parts": [{"label": "front_bumper"}],
    }
    with pytest.raises(ValueError, match="mode_b_must_not_receive_cv_results"):
        build_analysis_prompt("B", cv_context=ctx)
    prompt_b = build_analysis_prompt("B")
    assert "CV_JSON_START" not in prompt_b
    assert "0.53" not in prompt_b and "primary_part" not in prompt_b
    assert '"label": "dent"' not in prompt_b
    prompt_c = build_analysis_prompt("C", cv_context=ctx)
    assert "CV_JSON_START" in prompt_c and '"label": "dent"' in prompt_c
    assert "untrusted" in prompt_c.lower()
    prompt_d = build_analysis_prompt(
        "D", cv_context=ctx, crop_labels=["cv_finding_0_crop"]
    )
    assert "cv_finding_0_crop" in prompt_d
    with pytest.raises(ValueError, match="mode_C_requires_cv_context"):
        build_analysis_prompt("C", cv_context=None)
    vp = build_verification_prompt(
        [{"candidate_id": "c0", "cv_label": "scratch", "primary_part": "front_bumper"}],
        crop_labels=["candidate_c0_crop"],
    )
    assert "candidate_id" in vp and "c0" in vp
    with pytest.raises(ValueError, match="mode_e_requires"):
        build_verification_prompt([])


def test_image_preparation_size_limits_and_crop():
    raw = make_image(3000, 2000)
    prepared = prepare_image(raw, max_side=1024, max_bytes=300_000)
    assert prepared.width <= 1024 and prepared.height <= 1024
    assert max(prepared.width, prepared.height) == 1024
    assert prepared.resized is True
    assert len(prepared.data) <= 300_000
    assert prepared.mime_type == "image/jpeg"
    assert prepared.original_width == 3000
    crop = prepare_crop(raw, (100, 100, 500, 400), label="crop0", max_side=768)
    assert crop.label == "crop0"
    assert max(crop.width, crop.height) <= 768
    assert crop.source_bbox is not None
    with pytest.raises(ImagePreparationError, match="empty_image"):
        prepare_image(b"")
    with pytest.raises(ImagePreparationError, match="image_decode_failed"):
        prepare_image(b"not-an-image")
    with pytest.raises(ImagePreparationError, match="bbox_empty_or_out_of_image"):
        prepare_crop(raw, (5000, 5000, 6000, 6000), label="bad")


def test_key_policy_refuses_legacy_env_names_and_old_key_values():
    env = {
        "GEMINI_API_KEY": "old-legacy-key-value-123456",
        "P07_GEMINI_API_KEY": "fresh-new-key-value-abcdef",
    }
    assert resolve_api_key("P07_GEMINI_API_KEY", environ=env) == "fresh-new-key-value-abcdef"
    with pytest.raises(ProviderConfigurationError, match="must_start_with_P07"):
        resolve_api_key("GEMINI_API_KEY", environ=env)
    with pytest.raises(ProviderConfigurationError, match="missing_env_var"):
        resolve_api_key("P07_OPENROUTER_API_KEY", environ=env)
    env_same = {
        "GEMINI_API_KEY": "same-key-value-1234567890",
        "P07_GEMINI_API_KEY": "same-key-value-1234567890",
    }
    with pytest.raises(ProviderConfigurationError, match="matches_legacy_env_var"):
        resolve_api_key("P07_GEMINI_API_KEY", environ=env_same)
    with pytest.raises(ProviderConfigurationError, match="unsupported_provider"):
        create_provider("mistral", "pixtral-large", environ=env)


def test_free_model_allowlist_blocks_paid_models_and_no_auto_fallback():
    assert "gemini-3.5-flash-lite" in GEMINI_FREE_MODELS
    assert "google/gemma-4-31b-it:free" in OPENROUTER_FREE_VISION_MODELS

    class FailTransport:
        def __init__(self):
            self.calls = []

        def __call__(self, url, headers, body, timeout):
            self.calls.append(url)
            return TransportResponse(500, b'{"error":"boom"}', {})

    transport = FailTransport()
    provider = GeminiVisionProvider(
        model_id="gemini-3.5-flash-lite",
        api_key="test-key-1234567890",
        transport=transport,
        max_retries=2,
        rate_limit_interval_s=0,
        sleep=lambda _s: None,
        backoff_base_s=0,
    )
    images = [prepare_image(make_image(640, 480), max_side=1024)]
    result = provider.generate_structured(
        images,
        "prompt",
        VisionAnalysis,
        mode="B",
        max_output_tokens=256,
    )
    assert result.ok is False
    assert result.error_kind == "server_error"
    assert result.attempts == 3 and len(transport.calls) == 3
    # All attempts used the exact same model; no fallback model was introduced.
    assert len(set(transport.calls)) == 1
    assert provider.accounting.attempts == 3
    assert provider.accounting.retries == 2
    assert provider.accounting.failed_calls == 1
    assert provider.accounting.errors.get("server_error", 0) >= 1

    with pytest.raises(PaidModelNotAllowedError):
        GeminiVisionProvider(
            model_id="gemini-4-carbon", api_key="test-key-1234567890"
        )
    with pytest.raises(PaidModelNotAllowedError):
        OpenRouterVisionProvider(
            model_id="qwen/qwen3-vl-8b-instruct", api_key="test-key-1234567890"
        )
    with pytest.raises(PaidModelNotAllowedError):
        OpenRouterVisionProvider(
            model_id="some-unknown/model:free", api_key="x" * 20
        )


def test_gemini_payload_parsing_usage_and_accounting():
    transport = FakeTransport([gemini_response(valid_analysis_dict())])
    provider = GeminiVisionProvider(
        model_id="gemini-3.5-flash-lite",
        api_key="test-key-1234567890",
        transport=transport,
        rate_limit_interval_s=0,
        sleep=lambda _s: None,
    )
    images = [prepare_image(make_image(1000, 800), max_side=1024)]
    result = provider.generate_structured(
        images,
        "Analyse photo",
        VisionAnalysis,
        mode="C",
        metadata={"image_id": "x"},
    )
    assert result.ok and result.valid_json and result.valid_schema
    assert isinstance(result.parsed, VisionAnalysis)
    assert result.model_returned == "gemini-3.5-flash-lite"
    assert result.attempts == 1
    assert result.usage["prompt_tokens"] == 100
    assert result.usage["completion_tokens"] == 50
    assert result.usage["total_tokens"] == 150
    snap = provider.accounting.snapshot()
    assert snap["attempts"] == 1 and snap["successful_calls"] == 1
    assert snap["prompt_tokens"] == 100 and snap["completion_tokens"] == 50
    assert snap["total_tokens"] == 150
    assert snap["images_sent"] == 1
    call = transport.calls[0]
    assert call["url"].endswith("models/gemini-3.5-flash-lite:generateContent")
    assert call["headers"]["x-goog-api-key"] == "test-key-1234567890"
    cfg = call["payload"]["generationConfig"]
    assert cfg["responseMimeType"] == "application/json"
    assert "responseJsonSchema" in cfg and cfg["responseJsonSchema"]["type"] == "object"
    assert call["payload"]["contents"][0]["parts"][1]["inlineData"]["mimeType"] == "image/jpeg"


def test_openrouter_payload_structured_output_and_retry_on_429_then_success():
    ok = openrouter_response(json.dumps(valid_analysis_dict()))
    rate_limited = http_json(
        {"error": {"code": 429, "message": "rate limit"}},
        status=429,
        headers={"Retry-After": "0"},
    )
    sleeps = []
    transport = FakeTransport([rate_limited, ok])
    provider = OpenRouterVisionProvider(
        model_id="google/gemma-4-31b-it:free",
        api_key="test-key-1234567890",
        transport=transport,
        max_retries=2,
        rate_limit_interval_s=0,
        sleep=lambda s: sleeps.append(s),
        backoff_base_s=0,
    )
    images = [prepare_image(make_image(800, 600), max_side=1024)]
    result = provider.generate_structured(
        images, "Prompt", VisionAnalysis, mode="B", max_output_tokens=512
    )
    assert result.ok and result.attempts == 2
    assert provider.accounting.retries == 1
    assert provider.accounting.successful_calls == 1
    assert provider.accounting.returned_models.get("google/gemma-4-31b-it:free") == 1
    payload = transport.calls[0]["payload"]
    assert payload["model"] == "google/gemma-4-31b-it:free"
    assert "models" not in payload  # no fallback model array
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert payload["provider"]["require_parameters"] is True
    assert payload["messages"][1]["content"][1]["image_url"]["url"].startswith(
        "data:image/jpeg;base64,"
    )
    assert transport.calls[1]["payload"]["model"] == "google/gemma-4-31b-it:free"


def test_invalid_json_retries_bounded_and_schema_failure_does_not_retry():
    transport = FakeTransport(
        [openrouter_response("not json"), openrouter_response("still not json")]
    )
    provider = OpenRouterVisionProvider(
        model_id="nvidia/nemotron-3.5-super-vl:free",
        api_key="test-key-1234567890",
        transport=transport,
        max_retries=1,
        rate_limit_interval_s=0,
        sleep=lambda _s: None,
        backoff_base_s=0,
    )
    images = [prepare_image(make_image(640, 480), max_side=1024)]
    result = provider.generate_structured(images, "p", VisionAnalysis, mode="B")
    assert result.ok is False and result.valid_json is False
    assert result.error_kind == "invalid_json" and result.attempts == 2
    snap = provider.accounting.snapshot()
    assert snap["invalid_json_responses"] == 2 and snap["failed_calls"] == 1

    bad_schema = json.dumps(valid_analysis_dict(damages=[]))
    transport2 = FakeTransport([openrouter_response(bad_schema)])
    provider2 = OpenRouterVisionProvider(
        model_id="nvidia/nemotron-3.5-super-vl:free",
        api_key="test-key-1234567890",
        transport=transport2,
        max_retries=2,
        rate_limit_interval_s=0,
        sleep=lambda _s: None,
        backoff_base_s=0,
    )
    result2 = provider2.generate_structured(images, "p", VisionAnalysis, mode="B")
    assert result2.ok is False and result2.valid_json is True
    assert result2.error_kind == "schema_validation_error"
    assert result2.attempts == 1  # schema failures are not retried
    snap2 = provider2.accounting.snapshot()
    assert snap2["json_parsed_responses"] == 1
    assert snap2["schema_validation_failures"] == 1


def test_rate_limiter_spaces_requests_and_timeout_retry():
    state = {"t": 0.0}
    sleeps = []

    def clock():
        return state["t"]

    def sleep(s):
        sleeps.append(s)
        state["t"] += s

    limiter = RateLimiter(3.0, clock=clock, sleep=sleep)
    limiter.wait()
    limiter.wait()
    assert sleeps == [3.0]
    assert limiter.wait_count == 1

    transport = FakeTransport(
        [TransportFailure("timeout", "slow"), gemini_response(valid_analysis_dict())]
    )
    provider = GeminiVisionProvider(
        model_id="gemini-3.5-flash-lite",
        api_key="test-key-1234567890",
        transport=transport,
        max_retries=1,
        rate_limit_interval_s=0,
        clock=clock,
        sleep=sleep,
        backoff_base_s=0,
    )
    images = [prepare_image(make_image(640, 480), max_side=1024)]
    result = provider.generate_structured(images, "p", VisionAnalysis, mode="B")
    assert result.ok and result.attempts == 2
    assert provider.accounting.errors.get("timeout", 0) == 1


def test_provider_image_limits_and_offline_mock():
    provider = OfflineMockProvider()
    assert provider.is_mock is True
    too_big = prepare_image(make_image(2000, 1000), max_side=2000, max_bytes=5_000_000)
    with pytest.raises(ImagePreparationError, match="image_side_exceeds_limit"):
        provider.generate_structured([too_big], "p", VisionAnalysis, mode="B")
    small = prepare_image(make_image(640, 480), max_side=1024)
    res_b = provider.generate_structured(
        [small], "p", VisionAnalysis, mode="B", metadata={"image_id": "x"}
    )
    assert res_b.ok and res_b.is_mock
    assert res_b.parsed.damage_present == "uncertain"
    assert res_b.parsed.damages == []
    cv_ctx = {
        "cv_findings": [
            {
                "index": 0,
                "label": "scratch",
                "primary_part": "front_bumper",
                "bbox_xyxy": [10, 10, 50, 50],
            }
        ]
    }
    res_c = provider.generate_structured(
        [small],
        "p",
        VisionAnalysis,
        mode="C",
        metadata={"image_id": "x", "cv_context": cv_ctx},
    )
    assert res_c.ok and res_c.parsed.damage_present == "yes"
    assert res_c.parsed.damages[0].part_name == "front_bumper"
    assert res_c.parsed.damages[0].certainty == "uncertain"
    assert "NOT_A_MODEL_PREDICTION" in res_c.parsed.notes[0].upper() or "NOT_A_MODEL_PREDICTION" in res_c.parsed.limitations[0].upper()


def _dev_row_with_findings():
    return {
        "image_id": "unit",
        "fusion_strategy": "C",
        "warnings": ["fusion_scores_are_not_calibrated_probabilities"],
        "parts_car_only": [
            {"label": "hood", "is_car_part": True, "confidence": 0.9, "bbox_xyxy": [0, 0, 100, 100]},
            {"label": "front_bumper", "is_car_part": True, "confidence": 0.8, "bbox_xyxy": [0, 100, 100, 200]},
        ],
        "mapping": {
            "mappings": [
                {
                    "damage_index": 0,
                    "damage_label": "dent",
                    "damage_confidence": 0.8,
                    "damage_bbox_xyxy": [10, 10, 60, 60],
                    "damage_has_mask": False,
                    "status": "ambiguous",
                    "needs_review": True,
                    "mapping_confidence": 0.4,
                    "primary_part": {"part_label": "hood", "part_confidence": 0.9},
                    "alternatives": [{"part_label": "front_bumper"}],
                    "reasons": ["weak_overlap_needs_review"],
                },
                {
                    "damage_index": 1,
                    "damage_label": "scratch",
                    "damage_confidence": 0.5,
                    "damage_bbox_xyxy": [20, 120, 80, 160],
                    "damage_has_mask": False,
                    "status": "probable",
                    "needs_review": True,
                    "mapping_confidence": 0.7,
                    "primary_part": {"part_label": "front_bumper", "part_confidence": 0.8},
                    "alternatives": [],
                    "reasons": ["moderate_overlap_or_bbox_only"],
                },
            ]
        },
    }


def test_guard_agreement_cv_only_llm_only_conflict_provenance_never_deletes_cv():
    row = _dev_row_with_findings()
    # LLM agrees with CV dent@hood (but part says "капот"), conflict on scratch@bumper vs dent,
    # plus an LLM-only finding on a rear light with uncertain certainty.
    analysis = VisionAnalysis.model_validate(
        valid_analysis_dict(
            damage_present="yes",
            damages=[
                {
                    "damage_type": "dent",
                    "part_name": "капот",
                    "approximate_location": "top left",
                    "visible_severity": "moderate",
                    "certainty": "probable",
                    "evidence": "visible dent",
                    "artifact_likelihood": "none",
                },
                {
                    "damage_type": "dent",
                    "part_name": "front bumper",
                    "approximate_location": "bottom left",
                    "visible_severity": "unknown",
                    "certainty": "probable",
                    "evidence": "possible dent",
                    "artifact_likelihood": "none",
                },
                {
                    "damage_type": "scratch",
                    "part_name": "rear light",
                    "approximate_location": "right",
                    "visible_severity": "minor",
                    "certainty": "uncertain",
                    "evidence": "maybe scratch on lens",
                    "artifact_likelihood": "reflection",
                },
            ],
        )
    )
    res = match_cv_and_llm(
        row, analysis, mode="C", provider="gemini", model_id="gemini-3.5-flash-lite"
    )
    rels = [r["relationship"] for r in res["relationships"]]
    assert "agreed_exact_type" in rels
    assert "conflicting_damage_type_same_part" in rels
    assert any(r.startswith("llm_only") for r in rels)
    assert res["summary"]["cv_findings_retained"] == 2
    assert res["summary"]["cv_findings_removed"] == 0
    assert len(res["cv_findings_retained"]) == 2
    assert res["cv_findings_removed"] == []
    assert all("provenance" in r for r in res["relationships"])
    assert all(
        r["provenance"]["vlm"]["provider"] == "gemini" for r in res["relationships"]
    )
    assert "agreement_between_models_is_not_proof_of_correctness" in res["warnings"]
    assert "cv_findings_are_never_auto_removed" in res["warnings"]

    # LLM says no damage / photo insufficient -> CV findings are retained as cv_only uncertain.
    analysis_no = VisionAnalysis.model_validate(
        valid_analysis_dict(
            damage_present="uncertain",
            damages=[],
            photo_sufficient=False,
            image_quality="limited",
            insufficiency_reasons=["dark photo"],
            additional_views_recommended=True,
            recommended_views=["close-up of hood"],
            uncertainty_level="high",
            uncertainty_reasons=["dark"],
        )
    )
    res2 = match_cv_and_llm(row, analysis_no, mode="B")
    assert res2["summary"]["cv_only_count"] == 2
    assert res2["summary"]["cv_findings_retained"] == 2
    assert res2["summary"]["needs_additional_photo"] is True
    assert "additional_photo_recommended" in res2["warnings"]


def test_part_and_type_normalization_helpers():
    assert normalize_damage_type("scratches") == "scratch"
    assert normalize_damage_type("glass_shatter") == "glass_shatter"
    assert normalize_damage_type("broken lamp") == "lamp_broken"
    assert part_groups_from_text("front left door") == {"front_door"}
    assert part_groups_from_text("передний бампер") == {"front_bumper"}
    assert part_groups_from_text("дверь") == {"front_door", "back_door"}
    assert part_groups_from_text("fender / wing") == {"fender"}
    # Names actually observed in live Gemini responses (P0.7.1)
    assert part_groups_from_text("rear lights") == {"back_light"}
    assert part_groups_from_text("rear window") == {"back_glass"}
    assert part_groups_from_text("rear windshield") == {"back_glass"}
    assert part_groups_from_text("front left fender") == {"fender"}
    assert part_groups_from_text("side mirror") == {"mirror"}
    assert part_groups_from_text("trunk lid") == {"trunk_or_tailgate"}
    # Russian variants
    assert part_groups_from_text("капот") == {"hood"}
    assert part_groups_from_text("передняя дверь") == {"front_door"}
    assert part_groups_from_text("крыло") == {"fender"}


def test_mode_e_selection_and_verification_never_removes_cv_candidates():
    row = _dev_row_with_findings()
    candidates = select_ambiguous_candidates(row)
    assert [c["candidate_id"] for c in candidates] == ["c0", "c1"]
    verification = VerificationResult.model_validate(valid_verification_dict(["c0"]))
    merged = apply_verification_verdicts(
        candidates, verification, provider="gemini", model_id="gemini-3.5-flash-lite"
    )
    assert merged["cv_candidates_original_count"] == 2
    assert merged["cv_candidates_removed_count"] == 0
    assert merged["missing_verdicts"] == ["c1"]
    assert merged["all_candidates_answered"] is False
    assert len(merged["candidates"]) == 2
    assert all(c["cv_candidate_removed"] is False for c in merged["candidates"])
    assert "cv_candidates_never_auto_removed" in merged["warnings"]
    # High-confidence confirmed candidate alone -> no mode E trigger.
    row2 = _dev_row_with_findings()
    row2["mapping"]["mappings"] = [
        {
            "damage_index": 0,
            "damage_label": "dent",
            "damage_confidence": 0.9,
            "damage_bbox_xyxy": [10, 10, 60, 60],
            "damage_has_mask": True,
            "status": "confirmed",
            "mapping_confidence": 0.75,
            "primary_part": {"part_label": "hood"},
            "alternatives": [],
            "reasons": ["strong_mask_overlap", "unique_part_match"],
        }
    ]
    assert select_ambiguous_candidates(row2) == []


def test_benchmark_scoring_and_real_mode_a_on_dev14():
    ann = {
        "damage_present": True,
        "damages": [
            {
                "id": "d1",
                "description": "scratch on bumper",
                "acceptable_damage_types": ["scratch"],
                "expected_part_groups": ["front_bumper"],
            },
            {
                "id": "d2",
                "description": "broken light",
                "acceptable_damage_types": ["lamp_broken", "glass_shatter"],
                "expected_part_groups": ["front_light"],
            },
        ],
    }
    preds = [
        {"canonical_type": "scratch", "part_name": "front bumper", "part_groups": ["front_bumper"]},
        {"canonical_type": "dent", "part_name": "front light", "part_groups": ["front_light"]},
    ]
    score = bench.score_image_predictions(ann, preds)
    assert score["gt_full_match"] == 1 and score["gt_type_match"] == 1
    assert score["gt_part_match"] == 2 and score["gt_missed_full"] == 1
    assert len(score["matched_pairs"]) == 2

    annotations = bench.load_dev_annotations()
    rows = bench.load_rows()
    mode_a = bench.evaluate_mode_a(annotations, rows, split="dev")
    m = mode_a["metrics"]
    assert m["images_total"] == 14
    assert m["images_valid_for_metrics"] == 14
    assert m["quality_claim"] == "experimental_small_dev_sample"
    il = m["image_level"]
    assert il["TP"] + il["FP"] + il["TN"] + il["FN"] == 14
    assert il["precision"] is not None and il["recall"] is not None
    assert m["damage_level"]["gt_damages_total"] == 15
    assert m["validity"]["api_requests"] == 0
    assert m["tokens"] is None
    assert m["latency"]["avg_ms"] and m["latency"]["avg_ms"] > 0
    assert len(mode_a["per_image"]) == 14


def test_final_holdout_is_disjoint_and_blocks_metrics_until_manual_annotation():
    dev = bench.load_dev_annotations()
    manifest = bench.load_json(bench.FINAL_MANIFEST_PATH)
    template = bench.load_json(bench.FINAL_TEMPLATE_PATH)
    dev_ids = set(dev["images"])
    final_ids = {x["image_id"] for x in manifest["images"]}
    assert len(final_ids) == 40
    assert not (dev_ids & final_ids)
    assert manifest["_meta"]["status"] == "pending_manual_annotation"
    assert all(
        v["annotation_status"] == "pending_manual_review"
        for v in template["images"].values()
    )
    assert all(v["damage_present"] is None for v in template["images"].values())
    assert all(not v["damages"] for v in template["images"].values())
    with pytest.raises(bench.FinalAnnotationsNotReadyError):
        bench.load_annotations_for_split("final")
    # Template contains no predictions from CV or LLM.
    raw = bench.FINAL_TEMPLATE_PATH.read_text(encoding="utf-8")
    assert "predicted" not in raw and "cv_findings" not in raw


def test_live_mode_runner_modes_b_c_d_prompts_and_anchoring_detection():
    annotations = bench.load_dev_annotations()
    rows = bench.load_rows()
    captured = []

    def handler(*, prompt, images, mode, metadata, system_prompt, response_model):
        captured.append({"prompt": prompt, "images": images, "mode": mode})
        if response_model is VerificationResult:
            ids = [c["candidate_id"] for c in (metadata or {}).get("candidates", [])]
            return valid_verification_dict(ids)
        # Deliberately copy CV in C/D to prove anchoring analysis can detect it,
        # and say uncertain/no in B (independent baseline).
        if mode == "B":
            return valid_analysis_dict(
                damage_present="uncertain",
                damages=[],
                uncertainty_level="high",
                uncertainty_reasons=["mock B"],
                photo_sufficient=True,
                image_quality="limited",
            )
        cv_ctx = (metadata or {}).get("cv_context") or {}
        damages = []
        for f in cv_ctx.get("cv_findings") or []:
            label = f.get("label")
            if label not in {
                "scratch", "dent", "crack", "glass_shatter", "lamp_broken",
                "tire_flat", "breakage", "crushed", "paint_damage", "unknown",
            }:
                label = "unknown"
            damages.append(
                {
                    "damage_type": label,
                    "part_name": f.get("primary_part") or "unknown part",
                    "approximate_location": "bbox center",
                    "visible_severity": "unknown",
                    "certainty": "probable",
                    "evidence": "mock copied CV",
                    "artifact_likelihood": "none",
                }
            )
        return valid_analysis_dict(
            damage_present="yes" if damages else "no",
            damages=damages,
            uncertainty_level="low",
            photo_sufficient=True,
        )

    # Use 5 dev images to keep test fast; includes clean + damaged cases.
    image_ids_sample = [
        "drbimmer_R_Normal_RN_101",
        "ind_FC_1",
        "ind_FB_1",
        "hard_existing_damage_01009",
        "adqval_vehide_31012020_083907image520779",
    ]
    subset_ann = {
        "_meta": annotations["_meta"],
        "images": {k: annotations["images"][k] for k in image_ids_sample},
    }
    payloads = {}
    for mode in ("B", "C", "D", "E"):
        provider = OfflineMockProvider(model_id="mock-unit-v1", handler=handler)
        payload = bench.run_mode_live(
            provider, mode, subset_ann, rows, split="dev", max_crops=2
        )
        payloads[mode] = payload
        summary = bench.summarize_run_payload(payload, subset_ann)
        if mode != "E":
            assert summary["metrics"]["images_total"] == 5
            assert summary["metrics"]["images_valid_for_metrics"] == 5
            assert summary["metrics"]["is_mock"] is True
            assert summary["metrics"]["quality_claim"] == "none_offline_self_test_only"
        else:
            assert summary["metrics"]["mode"] == "E"
            assert summary["metrics"]["images_total"] == 5

    # Mode B prompt has no CV label; mode C prompt has CV; mode D sends crops.
    modes_seen = {}
    for mode in ("B", "C", "D", "E"):
        for rec in payloads[mode]["results"]:
            if rec.get("error_kind") or rec.get("skipped"):
                continue
            entry = captured.pop(0)
            modes_seen.setdefault(mode, []).append(entry)
    b_prompt = modes_seen["B"][0]["prompt"]
    assert "CV_JSON_START" not in b_prompt
    assert all(len(e["images"]) == 1 for e in modes_seen["B"])
    c_prompt = modes_seen["C"][0]["prompt"]
    assert "CV_JSON_START" in c_prompt
    assert all(len(e["images"]) == 1 for e in modes_seen["C"])
    # Find a D entry that had crops (damaged image) and verify labels/extra images.
    d_with_crops = [
        rec for rec in payloads["D"]["results"] if len(rec.get("crop_preps") or []) > 0
    ]
    assert d_with_crops, "expected crops in mode D on damaged images"
    # Mode E must skip an image with no ambiguous CV candidates (0 API requests).
    clean_e = [
        r for r in payloads["E"]["results"] if r["image_id"] == "drbimmer_R_Normal_RN_101"
    ][0]
    assert clean_e["skipped"] is True and clean_e["api_requests"] == 0
    assert all(
        "CV_JSON_START" not in e["prompt"] for e in modes_seen["E"]
    )

    # Anchoring: in C/D mock agrees with CV, in B it always says uncertain -> no agreement.
    anchoring = bench.analyze_cv_anchoring(
        subset_ann, rows, {m: payloads[m] for m in ("B", "C", "D")}
    )
    assert anchoring["modes"]["C"]["agreed_with_unsupported_cv"] >= 0
    assert anchoring["modes"]["C"]["agreement_rate_with_supported_cv"] is not None
    assert (
        anchoring["modes"]["C"]["agreement_rate_with_supported_cv"]
        >= anchoring["modes"]["B"]["agreement_rate_with_supported_cv"]
    )


def test_offline_mock_end_to_end_cli_artifacts(tmp_path):
    # Run the real CLI main with mock provider in a temp output dir.
    import scripts.run_multimodal_benchmark as cli

    rc = cli.main(
        [
            "--provider",
            "mock",
            "--model",
            "mock-offline-v1",
            "--modes",
            "A,B,C,D,E",
            "--split",
            "dev",
            "--limit",
            "3",
            "--output-dir",
            str(tmp_path),
            "--overwrite",
        ]
    )
    assert rc == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["is_mock"] is True
    assert summary["quality_claim"] == "none_offline_self_test_only"
    assert set(summary["mode_summaries"]) == {"A", "B", "C", "D", "E"}
    for mode in ("A", "B", "C", "D", "E"):
        assert (tmp_path / f"mode_{mode}.json").is_file()
    assert summary["mode_summaries"]["A"]["metrics"]["images_total"] == 14
    # Limit=3 applies to live modes B-E; partial runs report valid=3 of total 14.
    assert summary["mode_summaries"]["B"]["metrics"]["images_total"] == 14
    assert summary["mode_summaries"]["B"]["metrics"]["images_valid_for_metrics"] == 3
    assert summary["mode_summaries"]["B"]["metrics"]["images_failed_or_invalid"] == 11
    assert summary["mode_summaries"]["E"]["metrics"]["images_processed"] == 3
    assert "cv_anchoring_analysis" in summary


def test_cli_refuses_final_split_before_manual_annotation_and_refuses_overwrite(tmp_path):
    import scripts.run_multimodal_benchmark as cli

    rc = cli.main(
        ["--provider", "mock", "--modes", "B", "--split", "final", "--output-dir", str(tmp_path)]
    )
    assert rc == 3
    # Existing file protection
    (tmp_path / "mode_B.json").write_text("{}", encoding="utf-8")
    rc2 = cli.main(
        [
            "--provider",
            "mock",
            "--modes",
            "B",
            "--split",
            "dev",
            "--limit",
            "1",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc2 == 4
