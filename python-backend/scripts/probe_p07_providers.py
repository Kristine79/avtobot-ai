"""Probe free-provider availability for P0.7 WITHOUT using any API keys.

Writes eval_results_multimodal/provider_research.json:
* static facts from official docs retrieved on 2026-12-26 with source URLs;
* live OpenRouter public models snapshot (no key required);
* keyless endpoint reachability probe;
* boolean check of legacy key env names (never prints/stores values).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval_results_multimodal" / "provider_research.json"
RETRIEVED = "2026-12-26"
LEGACY_KEYS = [
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "HF_TOKEN",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
]

SOURCES = {
    "gemini_pricing": "https://ai.google.dev/gemini-api/docs/pricing",
    "gemini_rate_limits": "https://ai.google.dev/gemini-api/docs/rate-limits",
    "gemini_available_regions": "https://ai.google.dev/gemini-api/docs/available-regions",
    "gemini_models": "https://ai.google.dev/gemini-api/docs/models",
    "gemini_structured_output": "https://ai.google.dev/gemini-api/docs/structured-output",
    "gemini_image_understanding": "https://ai.google.dev/gemini-api/docs/image-understanding",
    "openrouter_limits": "https://openrouter.ai/docs/api-reference/limits",
    "openrouter_models": "https://openrouter.ai/api/v1/models",
    "openrouter_structured_outputs": "https://openrouter.ai/docs/guides/features/structured-outputs",
    "openrouter_image_inputs": "https://openrouter.ai/docs/guides/overview/multimodal/image-understanding",
    "openrouter_free_router": "https://openrouter.ai/docs/cookbook/get-started/free-models-router-playground",
    "huggingface_pricing": "https://huggingface.co/docs/inference-providers/pricing",
    "mistral_pricing": "https://mistral.ai/pricing",
    "mistral_api_pricing": "https://docs.mistral.ai/inference/pricing",
    "mistral_vision": "https://docs.mistral.ai/inference/conversations/vision",
    "mistral_structured_output": "https://docs.mistral.ai/inference/conversations/structured-output/custom",
    "alibaba_free_quota": "https://www.alibabacloud.com/help/en/model-studio/new-free-quota",
    "groq_rate_limits": "https://console.groq.com/docs/rate-limits",
}

STATIC_PROVIDERS = [
    {
        "provider": "Google AI Studio / Gemini API",
        "family": "Google Gemini Flash / Flash-Lite, Gemma 4",
        "free_inference_confirmed": True,
        "confirmation": (
            "Official pricing page marks Free Tier 'Free of charge' for gemini-3.8-flash, "
            "gemini-3.6-flash, gemini-3.5-flash-lite, gemini-3.1-flash-lite, gemini-2.5-flash-lite "
            "and Gemma 4. Free tier has limited access to certain models; Gemini 4 Carbon/Neon are "
            "NOT available on Free tier. Free-tier content is used to improve Google products."
        ),
        "vision_support": "Yes (PNG/JPEG/WEBP/HEIC/HEIF; inline request limit 20MB; images can be base64 or File API).",
        "structured_output": (
            "Yes, JSON Schema structured output documented (subset of JSON Schema; some constraints "
            "like minLength/maxLength are ignored server-side and must be validated client-side)."
        ),
        "rate_limits": (
            "Google now publishes active per-project free-tier RPM/TPM/RPD only in AI Studio "
            "(https://aistudio.google.com/rate-limit); docs state limits vary by model, reset daily at "
            "midnight Pacific, and are not guaranteed. Adapter uses conservative local rate limiting "
            "(default 6.5s between requests) and records retries/429 waits."
        ),
        "regional": (
            "Official available-regions list includes Netherlands etc. but does NOT include Russia. "
            "Key creation/use must be in a supported region. Current probe egress was NL on 2026-12-26."
        ),
        "api_key": "New Google AI Studio key in P07_GEMINI_API_KEY; no billing enabled; legacy GEMINI_API_KEY not used.",
        "status_for_p07": "eligible_free_with_new_key",
        "models_verified_free": [
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-2.5-flash-lite (legacy limited access for prior users)",
        ],
        "notes": (
            "gemini-2.5-flash is deprecated and routes to gemini-3.5-flash-lite; model list endpoint "
            "without a key returned permission denied, so no keyless verification was possible."
        ),
    },
    {
        "provider": "OpenRouter",
        "family": "Aggregator: Gemma 4, Nemotron 3.5 Super VL, free router (Qwen VL/Pixtral paid only)",
        "free_inference_confirmed": True,
        "confirmation": (
            "Public /api/v1/models snapshot shows ':free' variants with prompt=0 and completion=0; "
            "docs define free variants and free models router. Free usage limits: <10 credits purchased "
            "all-time -> 20 RPM and 50 RPD; >=10 credits -> 20 RPM and 1000 RPD."
        ),
        "vision_support": "Yes for listed image-input free models; base64 images via image_url data URL.",
        "structured_output": (
            "Supported per endpoint via response_format json_schema (strict). Snapshot: "
            "nvidia/nemotron-3.5-super-vl:free lists structured_outputs; Gemma 4 free variants list "
            "response_format but not structured_outputs, so strict schema enforcement may vary. "
            "Adapter sends json_schema with provider.require_parameters=true and validates with Pydantic."
        ),
        "rate_limits": (
            "Free models: 20 RPM, 50 requests/day for accounts with <10 credits purchased; 1000/day "
            "if >=10 credits ever purchased. 14-image dev run x 4 modes = up to 56 requests, so it "
            "exceeds 50 RPD and must be split across days or use fewer images/modes. Do not add credits."
        ),
        "regional": "Public endpoint reachable from current environment (HTTP 200 without key). Check account ToS/region.",
        "api_key": "New OpenRouter key in P07_OPENROUTER_API_KEY; no paid credits/fallbacks.",
        "status_for_p07": "eligible_free_with_new_key",
        "notes": (
            "Free Models Router 'openrouter/free' only routes to free models but identity is non-deterministic; "
            "record returned model. Never add paid models to a fallback array (OpenRouter warns fallbacks to "
            "paid models are billed). Qwen3-VL/Pixtral entries in snapshot are paid, not free."
        ),
    },
    {
        "provider": "Hugging Face Inference Providers",
        "family": "HF router / community models",
        "free_inference_confirmed": False,
        "confirmation": (
            "Official pricing page: Free Users receive NO monthly credits; Inference Providers require "
            "purchasing credits or upgrading to PRO ($2/month included credits). Not a 0-budget API."
        ),
        "vision_support": "Depends on model; router reachable but inference requires token/billing.",
        "structured_output": "Depends on model/provider; not evaluated because not free.",
        "rate_limits": "Paid credits / PRO plan; no free allowance for new free accounts per pricing page.",
        "regional": "Router reachable (HTTP 200 without key); inference requires auth.",
        "api_key": "Not used (would require paid credits or PRO). Old HF_TOKEN not used.",
        "status_for_p07": "excluded_not_free",
    },
    {
        "provider": "Mistral AI / Pixtral",
        "family": "Pixtral Large/12B, Mistral Large/Small multimodal",
        "free_inference_confirmed": False,
        "confirmation": (
            "API pricing page lists pay-as-you-go token prices for all generalist/multimodal API models "
            "(e.g. Pixtral Large listed on OpenRouter at $2/$6 per 1M tokens); no free API inference tier "
            "is documented. Mistral Vibe Free is a chat UI plan, not an API key tier."
        ),
        "vision_support": "Yes via Chat Completions image_url; Pixtral Large max 1024x1024.",
        "structured_output": "Yes, custom json_schema structured output documented.",
        "rate_limits": "Paid API per token; not free.",
        "regional": "API endpoint reachable (401 without key).",
        "api_key": "Not used (paid). Old MISTRAL_API_KEY not used.",
        "status_for_p07": "excluded_not_free",
    },
    {
        "provider": "Alibaba Cloud Model Studio (Qwen VL)",
        "family": "Qwen3-VL / Qwen-VL",
        "free_inference_confirmed": False,
        "confirmation": (
            "New-user free quota exists only in Singapore region, valid 90 days, typically 1M tokens "
            "per model. Free Quota Only mode is DISABLED by default; after quota is exhausted calls "
            "auto-switch to pay-as-you-go and can incur charges. Not a safe permanent free tier for a "
            "0-ruble budget without explicit account setup and Free Quota Only; not used. OpenRouter's "
            "Qwen3-VL entries in current snapshot are paid (no ':free' Qwen VL listed)."
        ),
        "vision_support": "Qwen VL models support images; free quota eligibility per model must be checked in console.",
        "structured_output": "Qwen VL supports JSON/structured output in paid API docs; not tested live.",
        "rate_limits": "New-user quota limited time/region; otherwise paid pay-as-you-go.",
        "regional": "Singapore region only for new-user quota; endpoint reachable (401 without key).",
        "api_key": "Not used (risk of auto pay-as-you-go).",
        "status_for_p07": "excluded_free_quota_auto_billing_risk",
    },
    {
        "provider": "Groq",
        "family": "Llama/Qwen/GPT-OSS hosted models",
        "free_inference_confirmed": False,
        "confirmation": (
            "Free plan limits page retrieved 2026-12-26 lists text/audio models only (e.g. gpt-oss, "
            "qwen3.8-27b, whisper); no vision-language model listed in the free-plan table."
        ),
        "vision_support": "No vision model listed in current free-plan limits table.",
        "structured_output": "Documented for text models, but no free vision model found.",
        "rate_limits": "Free plan model table varies; see console limits page.",
        "regional": "Endpoint reachable (401 without key).",
        "api_key": "Not used.",
        "status_for_p07": "excluded_no_free_vision_model_in_snapshot",
    },
]


def _probe_url(url: str, method: str = "GET", timeout: float = 20.0) -> dict:
    req = urllib.request.Request(url, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(200000)
            return {"status": resp.status, "ok": 200 <= resp.status < 300}
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "ok": False}
    except Exception as exc:
        return {"status": None, "ok": False, "error": type(exc).__name__}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    openrouter_snapshot: dict = {"retrieved_on": RETRIEVED, "source": SOURCES["openrouter_models"]}
    try:
        with urllib.request.urlopen(SOURCES["openrouter_models"], timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data") or []
        free = [
            m
            for m in models
            if float((m.get("pricing") or {}).get("prompt", 1)) == 0
            and float((m.get("pricing") or {}).get("completion", 1)) == 0
        ]
        free_vision_text = []
        for m in free:
            arch = m.get("architecture") or {}
            inputs = arch.get("input_modalities") or []
            outputs = arch.get("output_modalities") or []
            # Only text-output vision-language models (exclude music/audio generation
            # models such as Lyria that also accept an image input).
            if "image" in inputs and outputs == ["text"]:
                free_vision_text.append(
                    {
                        "id": m.get("id"),
                        "name": m.get("name"),
                        "context_length": m.get("context_length"),
                        "input_modalities": inputs,
                        "output_modalities": outputs,
                        "pricing": m.get("pricing"),
                        "supported_parameters": m.get("supported_parameters"),
                    }
                )
        paid_qwen_pixtral = [
            {
                "id": m.get("id"),
                "pricing": m.get("pricing"),
                "input_modalities": (m.get("architecture") or {}).get("input_modalities"),
            }
            for m in models
            if any(k in str(m.get("id", "")) for k in ("qwen3-vl", "qwen2.5-vl", "pixtral"))
            and not (
                float((m.get("pricing") or {}).get("prompt", 1)) == 0
                and float((m.get("pricing") or {}).get("completion", 1)) == 0
            )
        ]
        openrouter_snapshot.update(
            {
                "total_models": len(models),
                "free_models_total": len(free),
                "free_vision_text_models": free_vision_text,
                "paid_qwen_or_pixtral_vision_models": paid_qwen_pixtral,
                "fetch_ok": True,
            }
        )
    except Exception as exc:
        openrouter_snapshot.update({"fetch_ok": False, "error": f"{type(exc).__name__}:{exc}"})

    network_probe = {
        "retrieved_on": RETRIEVED,
        "no_api_keys_used": True,
        "endpoints": {
            "generativelanguage.googleapis.com (GET /v1beta/models, no key)": _probe_url(
                "https://generativelanguage.googleapis.com/v1beta/models"
            ),
            "openrouter.ai/api/v1/models (public)": _probe_url(
                "https://openrouter.ai/api/v1/models"
            ),
            "router.huggingface.co/v1/models (public)": _probe_url(
                "https://router.huggingface.co/v1/models"
            ),
            "api.mistral.ai/v1/models (no key)": _probe_url(
                "https://api.mistral.ai/v1/models"
            ),
            "api.groq.com/openai/v1/models (no key)": _probe_url(
                "https://api.groq.com/openai/v1/models"
            ),
            "dashscope-intl.aliyuncs.com/compatible-mode/v1/models (no key)": _probe_url(
                "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/models"
            ),
        },
        "egress_country_note": (
            "Keyless probe on 2026-12-26 used egress in NL (checked separately via ipinfo.io); "
            "NL is in Gemini API available-regions list, Russia is not. User must verify their own region."
        ),
    }

    env_probe = {
        "legacy_key_env_names_present_boolean_only": [
            k for k in LEGACY_KEYS if bool((os.environ.get(k) or "").strip())
        ],
        "p07_key_env_names_present": sorted(
            k for k in os.environ if k.startswith("P07_") and (os.environ.get(k) or "").strip()
        ),
        "legacy_keys_used": False,
        "note": (
            "Legacy/old key values are never read into this file or used by the benchmark. "
            "Only a fresh env var starting with P07_ is accepted by the adapter."
        ),
    }

    payload = {
        "version": "p07.provider_research.v1",
        "retrieved_on": RETRIEVED,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sources": SOURCES,
        "providers": STATIC_PROVIDERS,
        "openrouter_models_snapshot": openrouter_snapshot,
        "network_probe": network_probe,
        "environment_probe": env_probe,
        "p07_adapter_allowlist": {
            "gemini": [
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-2.5-flash-lite",
            ],
            "openrouter": [
                "particle-ai/particle-1:free",
                "nvidia/nemotron-3.5-super-vl:free",
                "google/gemma-4-26b-a4b-it:free",
                "google/gemma-4-31b-it:free",
                "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                "openrouter/free",
            ],
            "paid_fallback_allowed": False,
        },
        "live_inference_status": (
            "NOT_RUN: no fresh free API key provided; existing legacy env keys intentionally not used. "
            "Adapter and benchmark are ready for a live run once P07_* key is supplied."
        ),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {OUT.relative_to(ROOT)}; openrouter fetch_ok="
        f"{openrouter_snapshot.get('fetch_ok')} free_vision_models="
        f"{len(openrouter_snapshot.get('free_vision_text_models') or [])}"
    )


if __name__ == "__main__":
    main()
