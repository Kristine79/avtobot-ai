"""Provider-agnostic Vision LLM adapter for AvtoBot AI P0.7.

Features:
* ``VisionLLMProvider`` interface with a single structured-output method;
* Gemini (Google AI Studio) and OpenRouter implementations, plus an explicitly
  labelled offline mock provider for plumbing self-tests;
* Pydantic validation of structured JSON output;
* bounded retry and local rate limiting;
* request/attempt/token/latency accounting;
* image size / bytes / crop count control via Pillow;
* strict refusal of paid models and automatic paid fallbacks;
* refusal of legacy key env names (only fresh ``P07_*`` env vars are read).
"""

from __future__ import annotations

import base64
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Callable, Generic, TypeVar

from PIL import Image, ImageOps
from pydantic import BaseModel, ValidationError

from vision_prompts import SYSTEM_PROMPT, VERIFIER_SYSTEM_PROMPT

T = TypeVar("T", bound=BaseModel)

RESEARCH_VERIFIED_ON = "2026-12-26"
LEGACY_KEY_ENV_NAMES = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "HF_TOKEN",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)

# Verified against official documentation / public models endpoint on 2026-12-26.
# Keep this list explicit: a model not listed here is refused, never assumed free.
GEMINI_FREE_MODELS = {
    "gemini-3.8-flash": (
        "Google AI Studio pricing page: Free Tier 'Free of charge' (retrieved 2026-12-26)"
    ),
    "gemini-3.6-flash": (
        "Google AI Studio pricing page: Free Tier 'Free of charge' (retrieved 2026-12-26)"
    ),
    "gemini-3.5-flash-lite": (
        "Google AI Studio pricing page: Free Tier 'Free of charge' (retrieved 2026-12-26)"
    ),
    "gemini-3.1-flash-lite": (
        "Google AI Studio pricing page: Free Tier 'Free of charge' (retrieved 2026-12-26)"
    ),
    "gemini-2.5-flash-lite": (
        "Google AI Studio pricing page: Free Tier 'Free of charge'; legacy limited access (retrieved 2026-12-26)"
    ),
}

OPENROUTER_FREE_VISION_MODELS = {
    "particle-ai/particle-1:free": (
        "OpenRouter public /api/v1/models: prompt=0, completion=0, text+image input, "
        "structured_outputs supported (retrieved 2026-12-26)"
    ),
    "nvidia/nemotron-3.5-super-vl:free": (
        "OpenRouter public /api/v1/models: prompt=0, completion=0, text+image+video input, "
        "structured_outputs supported (retrieved 2026-12-26)"
    ),
    "google/gemma-4-26b-a4b-it:free": (
        "OpenRouter public /api/v1/models: prompt=0, completion=0, image+text+video input (retrieved 2026-12-26)"
    ),
    "google/gemma-4-31b-it:free": (
        "OpenRouter public /api/v1/models: prompt=0, completion=0, image+text+video input (retrieved 2026-12-26)"
    ),
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free": (
        "OpenRouter public /api/v1/models: prompt=0, completion=0, text+image input (retrieved 2026-12-26)"
    ),
    "openrouter/free": (
        "OpenRouter Free Models Router: routes only to free models matching requested features "
        "(docs retrieved 2026-12-26); returned model identity must be recorded"
    ),
}


class VisionProviderError(RuntimeError):
    """Base error for the multimodal adapter."""


class ProviderConfigurationError(VisionProviderError):
    """Bad adapter configuration (missing/invalid key, unsupported provider)."""


class PaidModelNotAllowedError(VisionProviderError):
    """Raised when a non-free model is requested or a paid fallback is attempted."""


class ImagePreparationError(VisionProviderError):
    """Raised when an image cannot be prepared or exceeds configured limits."""


@dataclass(frozen=True)
class PreparedImage:
    data: bytes
    mime_type: str
    width: int
    height: int
    original_width: int
    original_height: int
    resized: bool
    label: str | None = None
    source_bbox: tuple[float, float, float, float] | None = None

    def base64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    def data_url(self) -> str:
        return f"data:{self.mime_type};base64,{self.base64()}"


def _encode_jpeg_limited(
    image: Image.Image, max_bytes: int, qualities: tuple[int, ...] = (85, 75, 65, 55, 45)
) -> bytes:
    for quality in qualities:
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=quality, optimize=True)
        data = buf.getvalue()
        if len(data) <= max_bytes:
            return data
    raise ImagePreparationError("image_exceeds_max_bytes_after_compression")


def prepare_image(
    data: bytes,
    *,
    max_side: int = 1024,
    max_bytes: int = 1_500_000,
    label: str | None = None,
) -> PreparedImage:
    """Validate, normalize orientation, resize and compress an image to limits."""

    if not data:
        raise ImagePreparationError("empty_image")
    if max_side < 64 or max_bytes < 1024:
        raise ImagePreparationError("invalid_image_limits")
    try:
        with Image.open(BytesIO(data)) as src:
            src.load()
            original_width, original_height = src.size
            img = ImageOps.exif_transpose(src).convert("RGB")
    except ImagePreparationError:
        raise
    except Exception as exc:
        raise ImagePreparationError(f"image_decode_failed:{type(exc).__name__}") from exc

    width, height = img.size
    resized = False
    longest = max(width, height)
    if longest > max_side:
        scale = max_side / float(longest)
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
        width, height = img.size
        resized = True

    encoded = _encode_jpeg_limited(img, max_bytes)
    return PreparedImage(
        data=encoded,
        mime_type="image/jpeg",
        width=width,
        height=height,
        original_width=original_width,
        original_height=original_height,
        resized=resized,
        label=label,
    )


def prepare_crop(
    data: bytes,
    bbox_xyxy: tuple[float, float, float, float] | list[float],
    *,
    label: str,
    margin_ratio: float = 0.25,
    min_box_side: int = 160,
    upscale_to: int = 512,
    max_side: int = 768,
    max_bytes: int = 1_200_000,
) -> PreparedImage:
    """Create a bounded JPEG crop around a CV bbox (for mode D/E)."""

    if len(bbox_xyxy) != 4:
        raise ImagePreparationError("bbox_must_have_4_values")
    try:
        with Image.open(BytesIO(data)) as src:
            src.load()
            original_width, original_height = src.size
            img = ImageOps.exif_transpose(src).convert("RGB")
    except Exception as exc:
        raise ImagePreparationError(f"image_decode_failed:{type(exc).__name__}") from exc

    w, h = img.size
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = max(0.0, min(w, x1))
    x2 = max(0.0, min(w, x2))
    y1 = max(0.0, min(h, y1))
    y2 = max(0.0, min(h, y2))
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise ImagePreparationError("bbox_empty_or_out_of_image")
    bw, bh = x2 - x1, y2 - y1
    mx, my = bw * margin_ratio, bh * margin_ratio
    x1, y1, x2, y2 = x1 - mx, y1 - my, x2 + mx, y2 + my
    # Ensure a minimum crop box around the bbox center.
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    if x2 - x1 < min_box_side:
        x1, x2 = cx - min_box_side / 2.0, cx + min_box_side / 2.0
    if y2 - y1 < min_box_side:
        y1, y2 = cy - min_box_side / 2.0, cy + min_box_side / 2.0
    x1 = max(0, round(x1))
    y1 = max(0, round(y1))
    x2 = min(w, round(x2))
    y2 = min(h, round(y2))
    if x2 <= x1 or y2 <= y1:
        raise ImagePreparationError("crop_box_empty")
    crop = img.crop((x1, y1, x2, y2))
    longest = max(crop.size)
    if longest < upscale_to:
        scale = upscale_to / float(longest)
        crop = crop.resize(
            (round(crop.width * scale), round(crop.height * scale)),
            Image.Resampling.LANCZOS,
        )
    longest = max(crop.size)
    resized = False
    if longest > max_side:
        scale = max_side / float(longest)
        crop = crop.resize(
            (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
            Image.Resampling.LANCZOS,
        )
        resized = True
    encoded = _encode_jpeg_limited(crop, max_bytes)
    return PreparedImage(
        data=encoded,
        mime_type="image/jpeg",
        width=crop.width,
        height=crop.height,
        original_width=original_width,
        original_height=original_height,
        resized=resized,
        label=label,
        source_bbox=(x1, y1, x2, y2),
    )


class RateLimiter:
    """Serialize calls with a minimum interval between requests."""

    def __init__(
        self,
        min_interval_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None
        self._lock = threading.Lock()
        self.wait_count = 0
        self.total_wait_s = 0.0

    def wait(self) -> float:
        with self._lock:
            now = self._clock()
            waited = 0.0
            if self._last is not None and self.min_interval_seconds > 0:
                elapsed = now - self._last
                if elapsed < self.min_interval_seconds:
                    waited = self.min_interval_seconds - elapsed
                    self._sleep(waited)
                    self.wait_count += 1
                    self.total_wait_s += waited
                    now = self._clock()
            self._last = now
            return waited


@dataclass
class RequestAccounting:
    provider: str
    model_id: str
    attempts: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    failed_attempts: int = 0
    retries: int = 0
    rate_limit_waits: int = 0
    rate_limit_wait_seconds: float = 0.0
    backoff_waits: int = 0
    backoff_seconds: float = 0.0
    json_parsed_responses: int = 0
    invalid_json_responses: int = 0
    schema_valid_responses: int = 0
    schema_validation_failures: int = 0
    usage_reported_responses: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    images_sent: int = 0
    image_bytes_sent: int = 0
    total_call_latency_ms: float = 0.0
    errors: dict[str, int] = field(default_factory=dict)
    returned_models: dict[str, int] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _inc_error(self, kind: str) -> None:
        self.errors[kind] = self.errors.get(kind, 0) + 1

    def record_attempt(self) -> None:
        with self._lock:
            self.attempts += 1

    def record_retry(self) -> None:
        with self._lock:
            self.retries += 1

    def record_rate_limit_wait(self, seconds: float) -> None:
        with self._lock:
            if seconds > 0:
                self.rate_limit_waits += 1
                self.rate_limit_wait_seconds += seconds

    def record_backoff_wait(self, seconds: float) -> None:
        with self._lock:
            if seconds > 0:
                self.backoff_waits += 1
                self.backoff_seconds += seconds

    def record_images(self, images: list[PreparedImage]) -> None:
        with self._lock:
            self.images_sent += len(images)
            self.image_bytes_sent += sum(len(img.data) for img in images)

    def record_failed_attempt(self, kind: str) -> None:
        with self._lock:
            self.failed_attempts += 1
            self._inc_error(kind)

    def record_invalid_json(self) -> None:
        with self._lock:
            self.invalid_json_responses += 1
            self.failed_attempts += 1
            self._inc_error("invalid_json")

    def record_json_parsed(self) -> None:
        with self._lock:
            self.json_parsed_responses += 1

    def record_schema_failure(self) -> None:
        with self._lock:
            self.schema_validation_failures += 1
            self.failed_attempts += 1
            self._inc_error("schema_validation_error")

    def record_schema_valid(self) -> None:
        with self._lock:
            self.schema_valid_responses += 1

    def record_usage(self, usage: dict[str, Any] | None) -> None:
        if not usage:
            return
        with self._lock:
            prompt = usage.get("prompt_tokens")
            completion = usage.get("completion_tokens")
            total = usage.get("total_tokens")
            if any(isinstance(v, int) and v >= 0 for v in (prompt, completion, total)):
                self.usage_reported_responses += 1
            if isinstance(prompt, int) and prompt >= 0:
                self.prompt_tokens += prompt
            if isinstance(completion, int) and completion >= 0:
                self.completion_tokens += completion
            if isinstance(total, int) and total >= 0:
                self.total_tokens += total
            elif isinstance(prompt, int) and isinstance(completion, int):
                self.total_tokens += prompt + completion

    def record_returned_model(self, model_returned: str | None) -> None:
        if not model_returned:
            return
        with self._lock:
            self.returned_models[model_returned] = (
                self.returned_models.get(model_returned, 0) + 1
            )

    def record_call_success(self, latency_ms: float) -> None:
        with self._lock:
            self.successful_calls += 1
            self.total_call_latency_ms += latency_ms

    def record_call_failure(self, kind: str, latency_ms: float) -> None:
        with self._lock:
            self.failed_calls += 1
            self.total_call_latency_ms += latency_ms
            self._inc_error(kind if kind else "unknown_error")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_latency = (
                round(
                    self.total_call_latency_ms
                    / max(1, self.successful_calls + self.failed_calls),
                    2,
                )
                if (self.successful_calls + self.failed_calls)
                else None
            )
            return {
                "provider": self.provider,
                "model_id": self.model_id,
                "attempts": self.attempts,
                "successful_calls": self.successful_calls,
                "failed_calls": self.failed_calls,
                "failed_attempts": self.failed_attempts,
                "retries": self.retries,
                "rate_limit_waits": self.rate_limit_waits,
                "rate_limit_wait_seconds": round(self.rate_limit_wait_seconds, 3),
                "backoff_waits": self.backoff_waits,
                "backoff_seconds": round(self.backoff_seconds, 3),
                "json_parsed_responses": self.json_parsed_responses,
                "invalid_json_responses": self.invalid_json_responses,
                "schema_valid_responses": self.schema_valid_responses,
                "schema_validation_failures": self.schema_validation_failures,
                "usage_reported_responses": self.usage_reported_responses,
                "prompt_tokens": self.prompt_tokens
                if self.usage_reported_responses
                else None,
                "completion_tokens": self.completion_tokens
                if self.usage_reported_responses
                else None,
                "total_tokens": self.total_tokens if self.usage_reported_responses else None,
                "images_sent": self.images_sent,
                "image_bytes_sent": self.image_bytes_sent,
                "total_call_latency_ms": round(self.total_call_latency_ms, 2),
                "avg_call_latency_ms": avg_latency,
                "errors": dict(self.errors),
                "returned_models": dict(self.returned_models),
            }


@dataclass(frozen=True)
class TransportResponse:
    status_code: int
    body: bytes
    headers: dict[str, str]


class TransportFailure(Exception):
    def __init__(self, kind: str, message: str = "") -> None:
        super().__init__(message or kind)
        self.kind = kind


def _header(headers: dict[str, str], name: str) -> str | None:
    lower = name.lower()
    for k, v in headers.items():
        if k.lower() == lower:
            return v
    return None


class UrllibTransport:
    """Small stdlib HTTP transport; injectable for offline tests."""

    def __call__(
        self, url: str, headers: dict[str, str], body: bytes, timeout: float
    ) -> TransportResponse:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return TransportResponse(
                    status_code=resp.status,
                    body=resp.read(),
                    headers={k: v for k, v in resp.headers.items()},
                )
        except urllib.error.HTTPError as exc:
            try:
                payload = exc.read()
            except Exception:
                payload = b""
            return TransportResponse(
                status_code=exc.code,
                body=payload,
                headers={k: v for k, v in (exc.headers or {}).items()},
            )
        except (socket.timeout, TimeoutError) as exc:
            raise TransportFailure("timeout", str(exc)) from exc
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, (socket.timeout, TimeoutError)):
                raise TransportFailure("timeout", str(exc)) from exc
            raise TransportFailure("connection_error", str(exc)) from exc
        except Exception as exc:
            raise TransportFailure("connection_error", str(exc)) from exc


@dataclass(frozen=True)
class RawModelResponse:
    text: str
    model_returned: str | None = None
    usage: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)


class ProviderRequestError(VisionProviderError):
    def __init__(
        self,
        kind: str,
        message: str = "",
        *,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message or kind)
        self.kind = kind
        self.message = message or kind
        self.retryable = retryable
        self.retry_after = retry_after


@dataclass
class ProviderCallResult(Generic[T]):
    ok: bool
    parsed: T | None
    provider: str
    model_id: str
    mode: str
    latency_ms: float
    attempts: int
    error_kind: str | None = None
    error: str | None = None
    valid_json: bool = False
    valid_schema: bool = False
    model_returned: str | None = None
    raw_text: str | None = None
    usage: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)
    is_mock: bool = False
    images_count: int = 0

    def to_dict(self, *, include_raw: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": self.ok,
            "provider": self.provider,
            "model_id": self.model_id,
            "model_returned": self.model_returned,
            "mode": self.mode,
            "latency_ms": round(self.latency_ms, 2),
            "attempts": self.attempts,
            "error_kind": self.error_kind,
            "error": self.error,
            "valid_json": self.valid_json,
            "valid_schema": self.valid_schema,
            "usage": self.usage,
            "warnings": list(self.warnings),
            "is_mock": self.is_mock,
            "images_count": self.images_count,
            "parsed": self.parsed.model_dump() if self.parsed is not None else None,
        }
        if include_raw:
            out["raw_text"] = self.raw_text
        return out


class VisionLLMProvider:
    """Common adapter logic shared by all providers."""

    provider_name = "base"
    is_mock = False
    free_verified_on = RESEARCH_VERIFIED_ON

    def __init__(
        self,
        *,
        model_id: str,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 2,
        rate_limit_interval_s: float = 3.0,
        max_image_side: int = 1024,
        max_image_bytes: int = 1_500_000,
        max_images_per_request: int = 5,
        transport: Callable[[str, dict[str, str], bytes, float], TransportResponse]
        | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        backoff_base_s: float = 1.0,
        retry_rate_limit: bool = True,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ProviderConfigurationError("model_id_required")
        self.model_id = model_id.strip()
        self._validate_model_id(self.model_id)
        if not api_key and not self.is_mock:
            raise ProviderConfigurationError("api_key_required")
        if timeout_s <= 0 or timeout_s > 300:
            raise ProviderConfigurationError("invalid_timeout")
        if max_retries < 0 or max_retries > 5:
            raise ProviderConfigurationError("max_retries_must_be_0_to_5")
        if rate_limit_interval_s < 0 or rate_limit_interval_s > 120:
            raise ProviderConfigurationError("invalid_rate_limit_interval")
        if max_images_per_request < 1 or max_images_per_request > 10:
            raise ProviderConfigurationError("invalid_max_images_per_request")
        self._api_key = api_key
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.rate_limit_interval_s = float(rate_limit_interval_s)
        self.max_image_side = int(max_image_side)
        self.max_image_bytes = int(max_image_bytes)
        self.max_images_per_request = int(max_images_per_request)
        self._clock = clock
        self._sleep = sleep
        self._backoff_base_s = backoff_base_s
        self.retry_rate_limit = bool(retry_rate_limit)
        self._transport = transport or UrllibTransport()
        self._rate_limiter = RateLimiter(
            self.rate_limit_interval_s, clock=clock, sleep=sleep
        )
        self.accounting = RequestAccounting(self.provider_name, self.model_id)

    def _validate_model_id(self, model_id: str) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def model_info(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model_id": self.model_id,
            "is_free_model": True,
            "is_mock": self.is_mock,
            "free_verified_on": self.free_verified_on,
            "model_whitelist": self.free_model_sources(),
        }

    def free_model_sources(self) -> dict[str, str]:
        return {}

    def _before_request(
        self, images: list[PreparedImage], schema: dict[str, Any], max_output_tokens: int
    ) -> None:
        return None

    def _set_rate_limiter_wait_callback(self, waited: float) -> None:
        if waited > 0:
            self.accounting.record_rate_limit_wait(waited)

    def _wait_rate_limit(self) -> None:
        waited = self._rate_limiter.wait()
        self._set_rate_limiter_wait_callback(waited)

    def _check_images(self, images: list[PreparedImage]) -> None:
        if not images:
            raise ProviderConfigurationError("at_least_one_image_required")
        if len(images) > self.max_images_per_request:
            raise ImagePreparationError(
                f"too_many_images:{len(images)}>{self.max_images_per_request}"
            )
        for img in images:
            if not isinstance(img, PreparedImage):
                raise ImagePreparationError("images_must_be_prepared_images")
            if max(img.width, img.height) > self.max_image_side:
                raise ImagePreparationError(
                    f"image_side_exceeds_limit:{max(img.width, img.height)}>{self.max_image_side}"
                )
            if len(img.data) > self.max_image_bytes:
                raise ImagePreparationError(
                    f"image_bytes_exceed_limit:{len(img.data)}>{self.max_image_bytes}"
                )

    def _post_json(
        self, url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> TransportResponse:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            return self._transport(url, headers, body, self.timeout_s)
        except TransportFailure as exc:
            retryable = exc.kind in {"timeout", "connection_error"}
            raise ProviderRequestError(
                exc.kind, str(exc), retryable=retryable
            ) from exc

    def _raise_for_http_status(
        self, response: TransportResponse, *, provider_label: str
    ) -> None:
        code = response.status_code
        if 200 <= code < 300:
            return
        body_text = response.body[:500].decode("utf-8", errors="replace")
        if code == 429:
            retry_after_raw = _header(response.headers, "Retry-After")
            retry_after = None
            if retry_after_raw:
                try:
                    retry_after = max(0.0, float(retry_after_raw))
                except ValueError:
                    retry_after = None
            raise ProviderRequestError(
                "rate_limited",
                f"{provider_label}_http_429:{body_text}",
                retryable=True,
                retry_after=retry_after,
            )
        if code in (401, 403):
            raise ProviderRequestError(
                "auth_or_region_denied",
                f"{provider_label}_http_{code}:{body_text}",
                retryable=False,
            )
        if code == 404:
            raise ProviderRequestError(
                "model_or_endpoint_not_found",
                f"{provider_label}_http_404:{body_text}",
                retryable=False,
            )
        if code == 408:
            raise ProviderRequestError(
                "timeout",
                f"{provider_label}_http_408:{body_text}",
                retryable=True,
            )
        if code == 400 or code == 422:
            raise ProviderRequestError(
                "bad_request",
                f"{provider_label}_http_{code}:{body_text}",
                retryable=False,
            )
        if code >= 500:
            raise ProviderRequestError(
                "server_error",
                f"{provider_label}_http_{code}:{body_text}",
                retryable=True,
            )
        raise ProviderRequestError(
            "http_error",
            f"{provider_label}_http_{code}:{body_text}",
            retryable=False,
        )

    def _request_once(
        self,
        images: list[PreparedImage],
        prompt: str,
        system_prompt: str,
        response_model: type[BaseModel],
        max_output_tokens: int,
        temperature: float,
        *,
        mode: str,
        metadata: dict[str, Any] | None,
    ) -> RawModelResponse:  # pragma: no cover - abstract
        raise NotImplementedError

    def generate_structured(
        self,
        images: list[PreparedImage],
        prompt: str,
        response_model: type[T],
        *,
        mode: str,
        metadata: dict[str, Any] | None = None,
        system_prompt: str = SYSTEM_PROMPT,
        max_output_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> ProviderCallResult[T]:
        """Call the model, parse strict JSON, validate Pydantic schema, account."""

        self._check_images(images)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ProviderConfigurationError("prompt_required")
        if not isinstance(response_model, type) or not issubclass(response_model, BaseModel):
            raise ProviderConfigurationError("response_model_must_be_pydantic_model")
        if mode not in {"B", "C", "D", "E"}:
            raise ProviderConfigurationError(f"unknown_mode:{mode}")
        if max_output_tokens < 32 or max_output_tokens > 16384:
            raise ProviderConfigurationError("invalid_max_output_tokens")

        schema = response_model.model_json_schema()
        max_attempts = 1 + self.max_retries
        attempts = 0
        last_error_kind: str | None = None
        last_error: str | None = None
        last_raw_text: str | None = None
        last_usage: dict[str, Any] | None = None
        model_returned: str | None = None
        warnings: list[str] = []
        valid_json_final = False
        parsed: T | None = None
        t0 = self._clock()

        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            if attempt > 1:
                self.accounting.record_retry()
            self._wait_rate_limit()
            self.accounting.record_attempt()
            self.accounting.record_images(images)
            try:
                raw = self._request_once(
                    images,
                    prompt,
                    system_prompt,
                    response_model,
                    max_output_tokens,
                    temperature,
                    mode=mode,
                    metadata=metadata,
                )
            except ProviderRequestError as exc:
                self.accounting.record_failed_attempt(exc.kind)
                last_error_kind = exc.kind
                last_error = exc.message
                retryable = exc.retryable and not (
                    exc.kind == "rate_limited" and not self.retry_rate_limit
                )
                if retryable and attempt < max_attempts:
                    wait_s = self._backoff_base_s * (2 ** (attempt - 1))
                    if exc.retry_after is not None:
                        wait_s = max(wait_s, exc.retry_after)
                    wait_s = min(wait_s, 60.0)
                    self._sleep(wait_s)
                    self.accounting.record_backoff_wait(wait_s)
                    continue
                break

            last_usage = raw.usage
            model_returned = raw.model_returned or model_returned
            warnings.extend(raw.warnings)
            self.accounting.record_returned_model(raw.model_returned)
            self.accounting.record_usage(raw.usage)
            last_raw_text = raw.text

            try:
                parsed_json = json.loads(raw.text)
            except Exception as exc:
                self.accounting.record_invalid_json()
                last_error_kind = "invalid_json"
                last_error = f"{type(exc).__name__}:{exc}"
                valid_json_final = False
                if attempt < max_attempts:
                    wait_s = min(self._backoff_base_s * (2 ** (attempt - 1)), 30.0)
                    self._sleep(wait_s)
                    self.accounting.record_backoff_wait(wait_s)
                    continue
                break

            valid_json_final = True
            self.accounting.record_json_parsed()
            try:
                validated = response_model.model_validate(parsed_json)
            except ValidationError as exc:
                self.accounting.record_schema_failure()
                last_error_kind = "schema_validation_error"
                last_error = str(exc)[:1500]
                break
            self.accounting.record_schema_valid()
            parsed = validated
            last_error_kind = None
            last_error = None
            break

        latency_ms = round((self._clock() - t0) * 1000.0, 2)
        if parsed is not None:
            self.accounting.record_call_success(latency_ms)
            return ProviderCallResult(
                ok=True,
                parsed=parsed,
                provider=self.provider_name,
                model_id=self.model_id,
                mode=mode,
                latency_ms=latency_ms,
                attempts=attempts,
                valid_json=valid_json_final,
                valid_schema=True,
                model_returned=model_returned,
                raw_text=last_raw_text,
                usage=last_usage,
                warnings=warnings,
                is_mock=self.is_mock,
                images_count=len(images),
            )
        final_kind = last_error_kind or "unknown_error"
        self.accounting.record_call_failure(final_kind, latency_ms)
        return ProviderCallResult(
            ok=False,
            parsed=None,
            provider=self.provider_name,
            model_id=self.model_id,
            mode=mode,
            latency_ms=latency_ms,
            attempts=attempts,
            error_kind=final_kind,
            error=last_error,
            valid_json=valid_json_final,
            valid_schema=False,
            model_returned=model_returned,
            raw_text=last_raw_text,
            usage=last_usage,
            warnings=warnings,
            is_mock=self.is_mock,
            images_count=len(images),
        )


def _usage_from_dict(data: dict[str, Any], *, gemini: bool = False) -> dict[str, Any]:
    def _as_int(value: Any) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return max(0, value)
        return None

    if gemini:
        prompt = _as_int(data.get("promptTokenCount"))
        completion = _as_int(data.get("candidatesTokenCount"))
        thoughts = _as_int(data.get("thoughtsTokenCount"))
        total = _as_int(data.get("totalTokenCount"))
        if completion is not None and thoughts is not None:
            completion_out = completion + thoughts
        else:
            completion_out = completion
    else:
        prompt = _as_int(data.get("prompt_tokens"))
        completion_out = _as_int(data.get("completion_tokens"))
        total = _as_int(data.get("total_tokens"))
    if total is None and prompt is not None and completion_out is not None:
        total = prompt + completion_out
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion_out,
        "total_tokens": total,
    }


class GeminiVisionProvider(VisionLLMProvider):
    provider_name = "gemini"
    endpoint_template = (
        "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    )
    free_models = GEMINI_FREE_MODELS

    def _validate_model_id(self, model_id: str) -> None:
        if model_id not in self.free_models:
            raise PaidModelNotAllowedError(
                f"gemini_model_not_in_verified_free_allowlist:{model_id}"
            )

    def free_model_sources(self) -> dict[str, str]:
        return dict(self.free_models)

    def _request_once(
        self,
        images: list[PreparedImage],
        prompt: str,
        system_prompt: str,
        response_model: type[BaseModel],
        max_output_tokens: int,
        temperature: float,
        *,
        mode: str,
        metadata: dict[str, Any] | None,
    ) -> RawModelResponse:
        schema = response_model.model_json_schema()
        parts: list[dict[str, Any]] = [{"text": prompt}]
        for img in images:
            parts.append(
                {
                    "inlineData": {
                        "mimeType": img.mime_type,
                        "data": img.base64(),
                    }
                }
            )
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
            },
        }
        url = self.endpoint_template.format(model=self.model_id)
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key or "",
        }
        resp = self._post_json(url, headers, payload)
        self._raise_for_http_status(resp, provider_label="gemini")
        try:
            body = json.loads(resp.body.decode("utf-8"))
        except Exception as exc:
            raise ProviderRequestError(
                "invalid_provider_response",
                f"gemini_envelope_json_error:{type(exc).__name__}",
                retryable=False,
            ) from exc
        if not isinstance(body, dict):
            raise ProviderRequestError(
                "invalid_provider_response", "gemini_envelope_not_object"
            )
        if "error" in body:
            err = body.get("error") or {}
            message = err.get("message") if isinstance(err, dict) else str(err)
            status = str(err.get("status") if isinstance(err, dict) else "")
            if status in {"RESOURCE_EXHAUSTED", "UNAVAILABLE"}:
                raise ProviderRequestError(
                    "rate_limited" if status == "RESOURCE_EXHAUSTED" else "server_error",
                    f"gemini_api_error:{status}:{message}",
                    retryable=True,
                )
            raise ProviderRequestError(
                "provider_error",
                f"gemini_api_error:{status}:{message}",
                retryable=False,
            )
        feedback = body.get("promptFeedback") or {}
        if feedback.get("blockReason"):
            raise ProviderRequestError(
                "blocked",
                f"gemini_blocked:{feedback.get('blockReason')}",
                retryable=False,
            )
        candidates = body.get("candidates") or []
        if not candidates:
            raise ProviderRequestError(
                "empty_response", "gemini_no_candidates", retryable=False
            )
        candidate = candidates[0] or {}
        finish_reason = candidate.get("finishReason")
        warnings: list[str] = []
        if finish_reason and finish_reason not in {"STOP", "MAX_TOKENS"}:
            warnings.append(f"gemini_finish_reason:{finish_reason}")
        content = candidate.get("content") or {}
        text_parts: list[str] = []
        for part in content.get("parts") or []:
            if not isinstance(part, dict):
                continue
            if part.get("thought") is True:
                continue
            text = part.get("text")
            if isinstance(text, str) and text:
                text_parts.append(text)
        text = "".join(text_parts)
        if not text:
            raise ProviderRequestError(
                "empty_response",
                f"gemini_empty_text:finish={finish_reason}",
                retryable=False,
            )
        usage = _usage_from_dict(body.get("usageMetadata") or {}, gemini=True)
        if finish_reason == "MAX_TOKENS":
            warnings.append("output_truncated_max_tokens")
        model_returned = body.get("modelVersion") or body.get("model") or self.model_id
        return RawModelResponse(
            text=text,
            model_returned=str(model_returned),
            usage=usage,
            warnings=warnings,
        )


def _openrouter_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    chunks.append(text)
        return "".join(chunks)
    return ""


class OpenRouterVisionProvider(VisionLLMProvider):
    provider_name = "openrouter"
    endpoint = "https://openrouter.ai/api/v1/chat/completions"
    free_models = OPENROUTER_FREE_VISION_MODELS

    def _validate_model_id(self, model_id: str) -> None:
        if model_id in self.free_models:
            return
        if model_id.endswith(":free") and ":free" in model_id and len(model_id) > 5:
            # OpenRouter documents ':free' as zero-priced variants; still we
            # only allow verified image-capable free models in this benchmark.
            raise PaidModelNotAllowedError(
                f"openrouter_free_model_not_in_verified_vision_allowlist:{model_id}"
            )
        raise PaidModelNotAllowedError(
            f"openrouter_model_not_free_verified:{model_id}"
        )

    def free_model_sources(self) -> dict[str, str]:
        return dict(self.free_models)

    def _request_once(
        self,
        images: list[PreparedImage],
        prompt: str,
        system_prompt: str,
        response_model: type[BaseModel],
        max_output_tokens: int,
        temperature: float,
        *,
        mode: str,
        metadata: dict[str, Any] | None,
    ) -> RawModelResponse:
        schema = response_model.model_json_schema()
        user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in images:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": img.data_url()},
                }
            )
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "avtobot_p07_vision",
                    "strict": True,
                    "schema": schema,
                },
            },
            "temperature": temperature,
            "max_tokens": max_output_tokens,
            "stream": False,
            "provider": {"require_parameters": True},
        }
        headers = {
            "Authorization": f"Bearer {self._api_key or ''}",
            "Content-Type": "application/json",
            "X-Title": "AvtoBot P0.7 research benchmark",
        }
        resp = self._post_json(self.endpoint, headers, payload)
        self._raise_for_http_status(resp, provider_label="openrouter")
        try:
            body = json.loads(resp.body.decode("utf-8"))
        except Exception as exc:
            raise ProviderRequestError(
                "invalid_provider_response",
                f"openrouter_envelope_json_error:{type(exc).__name__}",
                retryable=False,
            ) from exc
        if not isinstance(body, dict):
            raise ProviderRequestError(
                "invalid_provider_response", "openrouter_envelope_not_object"
            )
        if "error" in body and body.get("error"):
            err = body.get("error")
            code = err.get("code") if isinstance(err, dict) else None
            message = err.get("message") if isinstance(err, dict) else str(err)
            if code == 429:
                raise ProviderRequestError(
                    "rate_limited",
                    f"openrouter_api_429:{message}",
                    retryable=True,
                )
            if code in (502, 503):
                raise ProviderRequestError(
                    "server_error",
                    f"openrouter_api_{code}:{message}",
                    retryable=True,
                )
            raise ProviderRequestError(
                "provider_error",
                f"openrouter_api_error:{code}:{message}",
                retryable=False,
            )
        choices = body.get("choices") or []
        if not choices:
            raise ProviderRequestError(
                "empty_response", "openrouter_no_choices", retryable=False
            )
        choice = choices[0] or {}
        message = choice.get("message") or {}
        text = _openrouter_message_text(message.get("content"))
        if not text:
            raise ProviderRequestError(
                "empty_response",
                f"openrouter_empty_text:finish={choice.get('finish_reason')}",
                retryable=False,
            )
        warnings: list[str] = []
        if choice.get("finish_reason") == "length":
            warnings.append("output_truncated_max_tokens")
        model_returned = body.get("model") or self.model_id
        if model_returned != self.model_id:
            warnings.append(f"routed_model:{model_returned}")
        usage = _usage_from_dict(body.get("usage") or {})
        return RawModelResponse(
            text=text,
            model_returned=str(model_returned),
            usage=usage,
            warnings=warnings,
        )


def default_mock_handler(
    *,
    prompt: str,
    images: list[PreparedImage],
    mode: str,
    metadata: dict[str, Any] | None,
    system_prompt: str,
    response_model: type[BaseModel],
) -> dict[str, Any] | str:
    """Deterministic offline plumbing stub. NOT a vision model prediction.

    In mode B it returns an explicit uncertain placeholder without looking at
    any CV data. In modes C/D it copies CV findings so the harness can verify
    that anchoring detection works; E returns uncertain verdicts.
    """

    metadata = metadata or {}
    if response_model.__name__ == "VerificationResult":
        candidates = metadata.get("candidates") or []
        return {
            "schema_version": "p07.verify.v1",
            "candidates": [
                {
                    "candidate_id": str(c.get("candidate_id", f"c{i}")),
                    "verdict": "uncertain",
                    "evidence_quality": "unknown",
                    "reasoning": "OFFLINE_SELF_TEST_PLACEHOLDER_NOT_A_MODEL_PREDICTION",
                }
                for i, c in enumerate(candidates)
            ],
            "photo_insufficient": False,
            "additional_photos_needed": False,
            "notes": ["offline_self_test_only_not_a_vision_model"],
        }
    cv_context = metadata.get("cv_context")
    if mode == "B" or not cv_context:
        return {
            "schema_version": "p07.vision.v1",
            "image_quality": "limited",
            "photo_sufficient": True,
            "insufficiency_reasons": [],
            "additional_views_recommended": False,
            "recommended_views": [],
            "vehicle_view": "unknown",
            "visible_parts": [],
            "damage_present": "uncertain",
            "damages": [],
            "artifacts": [],
            "uncertainty_level": "high",
            "uncertainty_reasons": ["offline_mock_has_no_vision"],
            "limitations": ["OFFLINE_SELF_TEST_ONLY_NOT_A_MODEL_PREDICTION"],
            "notes": ["offline_self_test_only_not_a_vision_model"],
        }
    damages = []
    for finding in cv_context.get("cv_findings") or []:
        bbox = finding.get("bbox_xyxy") or [0, 0, 0, 0]
        try:
            cx = (float(bbox[0]) + float(bbox[2])) / 2.0
            cy = (float(bbox[1]) + float(bbox[3])) / 2.0
            loc = f"cv_bbox_center_approx_{int(cx)}_{int(cy)}"
        except Exception:
            loc = "unknown"
        label = finding.get("label")
        if label not in {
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
        }:
            label = "unknown"
        damages.append(
            {
                "damage_type": label,
                "part_name": finding.get("primary_part") or "unknown_part",
                "approximate_location": loc,
                "visible_severity": "unknown",
                "certainty": "uncertain",
                "evidence": "OFFLINE_SELF_TEST_COPIED_FROM_CV_NOT_A_MODEL_PREDICTION",
                "artifact_likelihood": "none",
            }
        )
    return {
        "schema_version": "p07.vision.v1",
        "image_quality": "limited",
        "photo_sufficient": True,
        "insufficiency_reasons": [],
        "additional_views_recommended": False,
        "recommended_views": [],
        "vehicle_view": "unknown",
        "visible_parts": [],
        "damage_present": "yes" if damages else "no",
        "damages": damages,
        "artifacts": [],
        "uncertainty_level": "high",
        "uncertainty_reasons": ["offline_mock_copies_cv_by_construction"],
        "limitations": ["OFFLINE_SELF_TEST_ONLY_NOT_A_MODEL_PREDICTION"],
        "notes": ["offline_self_test_only_not_a_vision_model"],
    }


class OfflineMockProvider(VisionLLMProvider):
    """Offline provider for adapter/evaluator self-tests only. Never real quality."""

    provider_name = "mock"
    is_mock = True
    free_verified_on = "not_applicable_mock"

    def __init__(
        self,
        *,
        model_id: str = "mock-offline-v1",
        handler: Callable[..., dict[str, Any] | str | RawModelResponse] | None = None,
        **kwargs: Any,
    ) -> None:
        if not model_id.startswith("mock-"):
            raise ProviderConfigurationError("mock_model_id_must_start_with_mock-")
        self._handler = handler or default_mock_handler
        kwargs.setdefault("rate_limit_interval_s", 0.0)
        kwargs.setdefault("backoff_base_s", 0.0)
        kwargs.setdefault("sleep", lambda _s: None)
        super().__init__(model_id=model_id, api_key=None, **kwargs)

    def _validate_model_id(self, model_id: str) -> None:
        if not model_id.startswith("mock-"):
            raise PaidModelNotAllowedError(f"mock_model_id_invalid:{model_id}")

    def _request_once(
        self,
        images: list[PreparedImage],
        prompt: str,
        system_prompt: str,
        response_model: type[BaseModel],
        max_output_tokens: int,
        temperature: float,
        *,
        mode: str,
        metadata: dict[str, Any] | None,
    ) -> RawModelResponse:
        result = self._handler(
            prompt=prompt,
            images=images,
            mode=mode,
            metadata=metadata,
            system_prompt=system_prompt,
            response_model=response_model,
        )
        if isinstance(result, RawModelResponse):
            return result
        if isinstance(result, str):
            text = result
        else:
            text = json.dumps(result, ensure_ascii=False)
        return RawModelResponse(
            text=text,
            model_returned=self.model_id,
            usage={"prompt_tokens": None, "completion_tokens": None, "total_tokens": None},
            warnings=["offline_mock_not_a_real_model"],
        )


def resolve_api_key(
    env_var: str, *, environ: dict[str, str] | os._Environ[str] | None = None
) -> str:
    """Read a fresh P07_* API key, refusing legacy/old key environment names."""

    env = os.environ if environ is None else environ
    if not isinstance(env_var, str) or not env_var.startswith("P07_"):
        raise ProviderConfigurationError(
            "api_key_env_must_start_with_P07_to_avoid_legacy_or_old_keys"
        )
    value = (env.get(env_var) or "").strip()
    if not value:
        raise ProviderConfigurationError(f"missing_env_var:{env_var}")
    if len(value) < 12:
        raise ProviderConfigurationError("api_key_looks_too_short")
    for legacy in LEGACY_KEY_ENV_NAMES:
        old = (env.get(legacy) or "").strip()
        if old and old == value:
            raise ProviderConfigurationError(
                "api_key_matches_legacy_env_var_use_a_fresh_key"
            )
    return value


def create_provider(
    provider_name: str,
    model_id: str,
    *,
    api_key_env: str | None = None,
    environ: dict[str, str] | os._Environ[str] | None = None,
    **kwargs: Any,
) -> VisionLLMProvider:
    name = (provider_name or "").strip().lower()
    if name == "gemini":
        env_var = api_key_env or "P07_GEMINI_API_KEY"
        key = resolve_api_key(env_var, environ=environ)
        return GeminiVisionProvider(model_id=model_id, api_key=key, **kwargs)
    if name == "openrouter":
        env_var = api_key_env or "P07_OPENROUTER_API_KEY"
        key = resolve_api_key(env_var, environ=environ)
        return OpenRouterVisionProvider(model_id=model_id, api_key=key, **kwargs)
    if name == "mock":
        return OfflineMockProvider(model_id=model_id, **kwargs)
    raise ProviderConfigurationError(f"unsupported_provider:{provider_name}")


__all__ = [
    "GEMINI_FREE_MODELS",
    "LEGACY_KEY_ENV_NAMES",
    "OPENROUTER_FREE_VISION_MODELS",
    "OfflineMockProvider",
    "OpenRouterVisionProvider",
    "PaidModelNotAllowedError",
    "PreparedImage",
    "ProviderCallResult",
    "ProviderConfigurationError",
    "ProviderRequestError",
    "RateLimiter",
    "RawModelResponse",
    "RequestAccounting",
    "TransportResponse",
    "UrllibTransport",
    "VisionLLMProvider",
    "VisionProviderError",
    "create_provider",
    "default_mock_handler",
    "prepare_crop",
    "prepare_image",
    "resolve_api_key",
]
