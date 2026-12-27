"""Feature flags and configuration for the experimental hybrid backend (P1.0).

Everything here is opt-in. With no environment variables set, the hybrid
pipeline is disabled and the existing behaviour (legacy detector / default
detector, ``/v2/assessment/photo``) is completely unchanged — production
default stays as it was.

Naming follows the existing ``AVTOBOT_DETECTOR`` convention.
"""

from __future__ import annotations

import os
from pathlib import Path

# Assessment modes understood by the hybrid layer.
MODE_LEGACY = "legacy"        # existing behaviour, hybrid layer not involved
MODE_CV_ONLY = "cv_only"      # local CV pipeline only, no LLM call
MODE_HYBRID = "hybrid"        # Gemini-first: independent LLM (mode B) + CV + fusion G
MODE_DEMO = "demo"            # offline demo: only cached evidence matched by SHA256

VALID_MODES = {MODE_LEGACY, MODE_CV_ONLY, MODE_HYBRID, MODE_DEMO}
HYBRID_MODES = {MODE_CV_ONLY, MODE_HYBRID, MODE_DEMO}

PIPELINE_VERSION = "p10.hybrid.v1"

ROOT = Path(__file__).resolve().parent


def _flag(name: str, default: str = "0") -> bool:
    return (os.getenv(name) or default).strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int, *, minimum: int = 1, maximum: int | None = None) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def _float_env(name: str, default: float, *, minimum: float = 1.0) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, value)


def hybrid_enabled() -> bool:
    """Master switch for all experimental hybrid endpoints. Default: off."""
    return _flag("AVTOBOT_HYBRID_ENABLED", "0")


def assessment_mode() -> str:
    """Default requested mode. Unknown values fall back to legacy (never to paid)."""
    mode = (os.getenv("AVTOBOT_ASSESSMENT_MODE") or MODE_LEGACY).strip().lower()
    return mode if mode in VALID_MODES else MODE_LEGACY


def allowed_hybrid_modes() -> set[str]:
    """Modes allowed through the experimental v3 API when the master flag is on.

    ``AVTOBOT_HYBRID_MODES`` is a comma-separated subset of cv_only,hybrid,demo.
    Default: all three (hybrid still cannot reach an external LLM without
    explicit consent AND the external-AI flag AND a configured free-tier key).
    """
    raw = os.getenv("AVTOBOT_HYBRID_MODES")
    if raw is None:
        return {MODE_CV_ONLY, MODE_HYBRID, MODE_DEMO}
    allowed = {m.strip().lower() for m in raw.split(",") if m.strip()}
    return allowed & HYBRID_MODES


def external_ai_enabled() -> bool:
    """Master gate for outgoing external AI calls. Default: off (0 RUB budget)."""
    return _flag("AVTOBOT_EXTERNAL_AI_ENABLED", "0")


def pricing_engine_enabled() -> bool:
    """Experimental deterministic pricing engine (P1.2). Default: off."""
    return _flag("AVTOBOT_PRICING_ENGINE_ENABLED", "0")


def llm_provider_name() -> str:
    value = (os.getenv("AVTOBOT_HYBRID_LLM_PROVIDER") or "gemini").strip().lower()
    return value if value in {"gemini", "openrouter"} else "gemini"


def llm_model_id() -> str:
    return (os.getenv("AVTOBOT_HYBRID_LLM_MODEL") or "gemini-3.5-flash-lite").strip()


def max_concurrent_assessments() -> int:
    """App-level concurrency cap (weak machines / small VPS)."""
    return _int_env("AVTOBOT_MAX_CONCURRENT", 1, minimum=1, maximum=16)


def llm_timeout_s() -> float:
    return _float_env("AVTOBOT_LLM_TIMEOUT_S", 60.0, minimum=1.0)


def request_timeout_s() -> float:
    return _float_env("AVTOBOT_REQUEST_TIMEOUT_S", 180.0, minimum=0.5)


def max_photos_per_assessment() -> int:
    return _int_env("AVTOBOT_MAX_PHOTOS", 10, minimum=1, maximum=20)


def rate_limit_per_minute() -> int:
    return _int_env("AVTOBOT_RATE_LIMIT_PER_MINUTE", 20, minimum=1, maximum=600)


def hybrid_api_key() -> str | None:
    value = (os.getenv("AVTOBOT_HYBRID_API_KEY") or "").strip()
    return value or None


def cors_origins() -> list[str]:
    """Explicit allowed origins only. Wildcard '*' is refused, never allowed."""
    raw = os.getenv("AVTOBOT_CORS_ORIGINS") or ""
    origins = []
    for item in raw.split(","):
        value = item.strip().rstrip("/")
        if value and value != "*":
            origins.append(value)
    return origins


def hitl_store_dir() -> Path:
    raw = (os.getenv("AVTOBOT_HITL_STORE_DIR") or "").strip()
    if raw:
        return Path(raw)
    return ROOT / ".local" / "hitl"
