from __future__ import annotations

import hmac
import json
import threading
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any

from fastapi import Body, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from detector import default_detector
from hitl_store import (
    AssessmentNotFound,
    HitlStoreError,
    InvalidAction,
    UnauthorizedAccess,
    add_action,
    create_entry,
    delete_manual_price,
    list_manual_prices,
    load_entry,
    new_assessment_id,
    set_scenario_selection,
    upsert_manual_price,
)
from hybrid_config import (
    HYBRID_MODES,
    MODE_DEMO,
    MODE_HYBRID,
    PIPELINE_VERSION,
    allowed_hybrid_modes,
    assessment_mode,
    cors_origins,
    external_ai_enabled,
    hitl_store_dir,
    hybrid_api_key,
    hybrid_enabled,
    max_concurrent_assessments,
    max_photos_per_assessment,
    rate_limit_per_minute,
    request_timeout_s,
)
from hybrid_contract import (
    CONTRACT_VERSION,
    HybridAssessmentCreated,
    HybridAssessmentResponse,
    HybridStatusResponse,
    ReviewAction,
    ReviewResponse,
    VehicleInfoInput,
)
from hybrid_pipeline import run_hybrid_assessment
from photo import MAX_UPLOAD_BYTES, InvalidPhoto, PhotoTooLarge, inspect_photo
from schemas import AssessmentResult
from workflow import assess_photo

app = FastAPI(title="AvtoBot AI - Python prototype", version="0.2.0")

# ---------------------------------------------------------------------------
# Middleware: CORS (explicit origins only) and request body size cap
# ---------------------------------------------------------------------------

_ORIGINS = cors_origins()
if _ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key", "X-Assessment-Token"],
    )


class _BodyTooLarge(Exception):
    pass


class _BodyLimitMiddleware:
    """Reject requests larger than the configured cap before multipart parsing."""

    def __init__(self, asgi_app: Any, max_body_bytes: int) -> None:
        self.app = asgi_app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in (scope.get("headers") or [])}
        raw_len = headers.get(b"content-length")
        if raw_len and raw_len.isdigit() and int(raw_len) > self.max_body_bytes:
            response = JSONResponse({"detail": "request_too_large"}, status_code=413)
            await response(scope, receive, send)
            return
        received = 0

        async def limited_receive() -> Any:
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body") or b"")
                if received > self.max_body_bytes:
                    raise _BodyTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            response = JSONResponse({"detail": "request_too_large"}, status_code=413)
            await response(scope, receive, send)


_MAX_BODY_BYTES = MAX_UPLOAD_BYTES * max_photos_per_assessment() + 2 * 1024 * 1024
app.add_middleware(_BodyLimitMiddleware, max_body_bytes=_MAX_BODY_BYTES)


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    # Sanitized: never echo user-supplied input / filenames / internal details.
    errors = [
        {"loc": [str(x) for x in err.get("loc", [])], "type": err.get("type", "invalid")}
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": "invalid_request", "errors": errors})


@app.exception_handler(Exception)
async def _unhandled_error_handler(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "internal_error"})


# ---------------------------------------------------------------------------
# Experimental v3 helpers: auth, rate limit, concurrency, timeout executor
# ---------------------------------------------------------------------------

_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def reset_rate_limiter_for_tests() -> None:
    with _RATE_LOCK:
        _RATE_BUCKETS.clear()


def _require_enabled() -> None:
    if not hybrid_enabled():
        raise HTTPException(status_code=503, detail="hybrid_experimental_disabled")


def _require_api_key(x_api_key: str | None) -> None:
    expected = hybrid_api_key()
    if expected and not hmac.compare_digest(expected, x_api_key or ""):
        raise HTTPException(status_code=401, detail="invalid_api_key")


def _enforce_rate_limit(request: Request) -> None:
    limit = rate_limit_per_minute()
    client = getattr(getattr(request, "client", None), "host", None) or "unknown"
    now = time.monotonic()
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS[client]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= limit:
            retry = max(1, int(60.0 - (now - bucket[0])))
            raise HTTPException(
                status_code=429,
                detail="rate_limit_exceeded",
                headers={"Retry-After": str(retry)},
            )
        bucket.append(now)
        if len(_RATE_BUCKETS) > 4096:
            # Bound memory: drop oldest-idle buckets defensively.
            for key in list(_RATE_BUCKETS.keys())[:1024]:
                if key != client:
                    _RATE_BUCKETS.pop(key, None)


_CONC_LOCK = threading.Lock()
_CONC_STATE: dict[str, Any] = {"limit": None, "sem": None}


def _get_semaphore() -> threading.BoundedSemaphore:
    limit = max_concurrent_assessments()
    with _CONC_LOCK:
        if _CONC_STATE["limit"] != limit or _CONC_STATE["sem"] is None:
            _CONC_STATE["limit"] = limit
            _CONC_STATE["sem"] = threading.BoundedSemaphore(limit)
        return _CONC_STATE["sem"]


_EXEC_LOCK = threading.Lock()
_EXECUTOR: ThreadPoolExecutor | None = None


def _get_executor() -> ThreadPoolExecutor:
    global _EXECUTOR
    if _EXECUTOR is None:
        with _EXEC_LOCK:
            if _EXECUTOR is None:
                _EXECUTOR = ThreadPoolExecutor(
                    max_workers=max(2, max_concurrent_assessments()),
                    thread_name_prefix="hybrid",
                )
    return _EXECUTOR


def _resolve_mode(requested: str | None) -> str:
    if requested is not None and requested.strip():
        mode = requested.strip().lower()
    else:
        default = assessment_mode()
        mode = default if default in HYBRID_MODES else ""
    if mode not in HYBRID_MODES:
        raise HTTPException(status_code=400, detail="mode_required_or_not_supported")
    if mode not in allowed_hybrid_modes():
        raise HTTPException(status_code=400, detail="mode_not_allowed")
    return mode


def _parse_vehicle(vehicle_json: str | None) -> dict[str, Any] | None:
    if vehicle_json is None or not vehicle_json.strip():
        return None
    if len(vehicle_json) > 4000:
        raise HTTPException(status_code=422, detail="invalid_vehicle_json")
    try:
        raw = json.loads(vehicle_json)
        if not isinstance(raw, dict):
            raise ValueError("not_object")
        vehicle = VehicleInfoInput.model_validate(raw)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(status_code=422, detail="invalid_vehicle_json") from exc
    return vehicle.model_dump()


# ---------------------------------------------------------------------------
# Existing endpoints (unchanged behaviour; production default)
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    detector = default_detector()
    return {"status": "ok", "engine": "langgraph", "detector": detector.name}


@app.post("/v2/assessment/photo", response_model=AssessmentResult)
def assessment(photo: UploadFile = File(...)):
    try:
        # Bounded read; do not trust filename or supplied content type.
        data = photo.file.read(MAX_UPLOAD_BYTES + 1)
        info = inspect_photo(data)
        return assess_photo(info, image_bytes=data)
    except PhotoTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except InvalidPhoto as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        photo.file.close()


# ---------------------------------------------------------------------------
# Experimental hybrid v3 endpoints (feature-flagged, default off)
# ---------------------------------------------------------------------------

@app.get("/v3/status", response_model=HybridStatusResponse)
def hybrid_status():
    return HybridStatusResponse(
        contract_version=CONTRACT_VERSION,
        pipeline_version=PIPELINE_VERSION,
        enabled=hybrid_enabled(),
        allowed_modes=sorted(allowed_hybrid_modes()) if hybrid_enabled() else [],
        external_ai_enabled=hybrid_enabled() and external_ai_enabled(),
        legacy_default_unchanged=True,
    )


@app.post("/v3/assessment", response_model=HybridAssessmentCreated)
def hybrid_assessment(
    request: Request,
    photos: list[UploadFile] = File(...),
    mode: str | None = Form(None),
    consent_external_ai: bool = Form(False),
    vehicle_json: str | None = Form(None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    _require_enabled()
    _require_api_key(x_api_key)
    _enforce_rate_limit(request)

    max_photos = max_photos_per_assessment()
    if not photos:
        raise HTTPException(status_code=422, detail="photos_required")
    if len(photos) > max_photos:
        raise HTTPException(status_code=422, detail="too_many_photos")

    mode = _resolve_mode(mode)
    vehicle = _parse_vehicle(vehicle_json)

    inspected: list[tuple[str, bytes, Any]] = []
    try:
        for index, upload in enumerate(photos):
            try:
                data = upload.file.read(MAX_UPLOAD_BYTES + 1)
                info = inspect_photo(data)
            except PhotoTooLarge as exc:
                raise HTTPException(
                    status_code=413, detail=f"photo_{index}:file_too_large_or_too_many_pixels"
                ) from exc
            except InvalidPhoto as exc:
                detail = str(exc) if str(exc) in {
                    "empty_file",
                    "invalid_or_unsupported_image",
                    "animated_image_not_supported",
                } else "invalid_or_unsupported_image"
                raise HTTPException(
                    status_code=422, detail=f"photo_{index}:{detail}"
                ) from exc
            finally:
                upload.file.close()
            photo_id = f"ph_{uuid.uuid4().hex[:12]}"
            inspected.append((photo_id, data, info))
    except HTTPException:
        raise

    semaphore = _get_semaphore()
    if not semaphore.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="concurrency_limit_reached",
            headers={"Retry-After": "2"},
        )
    try:
        assessment_id = new_assessment_id()
        future = _get_executor().submit(
            run_hybrid_assessment,
            inspected,
            assessment_id=assessment_id,
            mode=mode,
            vehicle=vehicle,
            consent_external_ai=bool(consent_external_ai),
        )
        try:
            payload = future.result(timeout=request_timeout_s())
        except FutureTimeout as exc:
            future.cancel()
            raise HTTPException(status_code=504, detail="processing_timeout") from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail="hybrid_processing_error") from exc

        try:
            validated = HybridAssessmentResponse.model_validate(payload).model_dump()
        except ValidationError as exc:
            raise HTTPException(status_code=500, detail="invalid_pipeline_response") from exc

        try:
            stored_id, owner_token = create_entry(
                validated, assessment_id=assessment_id, store_dir=hitl_store_dir()
            )
        except HitlStoreError as exc:
            raise HTTPException(status_code=500, detail="review_store_unavailable") from exc

        return HybridAssessmentCreated.model_validate(
            {**validated, "assessment_id": stored_id, "owner_token": owner_token}
        )
    finally:
        semaphore.release()


@app.get("/v3/assessment/{assessment_id}", response_model=HybridAssessmentResponse)
def hybrid_get_assessment(
    assessment_id: str,
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_assessment_token: str | None = Header(default=None, alias="X-Assessment-Token"),
):
    _require_enabled()
    _require_api_key(x_api_key)
    _enforce_rate_limit(request)
    if not x_assessment_token:
        raise HTTPException(status_code=403, detail="assessment_token_required")
    try:
        entry = load_entry(assessment_id, x_assessment_token, store_dir=hitl_store_dir())
    except AssessmentNotFound as exc:
        raise HTTPException(status_code=404, detail="assessment_not_found") from exc
    except UnauthorizedAccess as exc:
        raise HTTPException(status_code=403, detail="invalid_assessment_token") from exc
    except (InvalidAction, HitlStoreError) as exc:
        raise HTTPException(status_code=404, detail="assessment_not_found") from exc
    try:
        return HybridAssessmentResponse.model_validate(entry["final"])
    except ValidationError as exc:
        raise HTTPException(status_code=500, detail="corrupted_assessment") from exc


@app.get("/v3/assessment/{assessment_id}/pricing")
def hybrid_get_pricing(
    assessment_id: str,
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_assessment_token: str | None = Header(default=None, alias="X-Assessment-Token"),
):
    _require_enabled()
    _require_api_key(x_api_key)
    _enforce_rate_limit(request)
    if not x_assessment_token:
        raise HTTPException(status_code=403, detail="assessment_token_required")
    try:
        entry = load_entry(assessment_id, x_assessment_token, store_dir=hitl_store_dir())
    except AssessmentNotFound as exc:
        raise HTTPException(status_code=404, detail="assessment_not_found") from exc
    except UnauthorizedAccess as exc:
        raise HTTPException(status_code=403, detail="invalid_assessment_token") from exc
    except (InvalidAction, HitlStoreError) as exc:
        raise HTTPException(status_code=404, detail="assessment_not_found") from exc
    from hybrid_config import pricing_engine_enabled
    if not pricing_engine_enabled():
        return {
            "assessment_id": assessment_id,
            "enabled": False,
            "repair_cost": None,
            "note": "pricing_engine_disabled",
        }
    from repair_cost_engine import build_repair_cost_estimate
    final = entry.get("final") or {}
    manual_prices = entry.get("manual_prices") or []
    scenario_selections = entry.get("scenario_selections") or {}
    try:
        estimate = build_repair_cost_estimate(
            final,
            manual_prices=manual_prices,
            scenario_selections=scenario_selections,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail="pricing_engine_error") from exc
    return {
        "assessment_id": assessment_id,
        "enabled": True,
        "revision": int(entry.get("revision") or 0),
        "scenario_selections": scenario_selections,
        "manual_prices": manual_prices,
        "estimate": estimate,
    }


@app.post("/v3/assessment/{assessment_id}/manual-price")
def hybrid_upsert_manual_price(
    assessment_id: str,
    request: Request,
    payload: dict[str, Any] = Body(...),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_assessment_token: str | None = Header(default=None, alias="X-Assessment-Token"),
):
    _require_enabled()
    _require_api_key(x_api_key)
    _enforce_rate_limit(request)
    if not x_assessment_token:
        raise HTTPException(status_code=403, detail="assessment_token_required")
    try:
        saved = upsert_manual_price(assessment_id, payload, x_assessment_token, store_dir=hitl_store_dir())
    except AssessmentNotFound as exc:
        raise HTTPException(status_code=404, detail="assessment_not_found") from exc
    except UnauthorizedAccess as exc:
        raise HTTPException(status_code=403, detail="invalid_assessment_token") from exc
    except InvalidAction as exc:
        raise HTTPException(status_code=422, detail="invalid_manual_price") from exc
    except HitlStoreError as exc:
        raise HTTPException(status_code=500, detail="review_store_unavailable") from exc
    return {"assessment_id": assessment_id, "manual_price": saved}


@app.post("/v3/assessment/{assessment_id}/scenario-selection")
def hybrid_set_scenario_selection(
    assessment_id: str,
    request: Request,
    payload: dict[str, Any] = Body(...),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_assessment_token: str | None = Header(default=None, alias="X-Assessment-Token"),
):
    _require_enabled()
    _require_api_key(x_api_key)
    _enforce_rate_limit(request)
    if not x_assessment_token:
        raise HTTPException(status_code=403, detail="assessment_token_required")
    try:
        result = set_scenario_selection(
            assessment_id, payload, x_assessment_token, store_dir=hitl_store_dir()
        )
    except AssessmentNotFound as exc:
        raise HTTPException(status_code=404, detail="assessment_not_found") from exc
    except UnauthorizedAccess as exc:
        raise HTTPException(status_code=403, detail="invalid_assessment_token") from exc
    except InvalidAction as exc:
        raise HTTPException(status_code=422, detail="invalid_scenario_selection") from exc
    except HitlStoreError as exc:
        raise HTTPException(status_code=500, detail="review_store_unavailable") from exc
    return result


@app.delete("/v3/assessment/{assessment_id}/manual-price/{manual_price_id}")
def hybrid_delete_manual_price(
    assessment_id: str,
    manual_price_id: str,
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_assessment_token: str | None = Header(default=None, alias="X-Assessment-Token"),
):
    _require_enabled()
    _require_api_key(x_api_key)
    _enforce_rate_limit(request)
    if not x_assessment_token:
        raise HTTPException(status_code=403, detail="assessment_token_required")
    try:
        result = delete_manual_price(assessment_id, manual_price_id, x_assessment_token, store_dir=hitl_store_dir())
    except AssessmentNotFound as exc:
        raise HTTPException(status_code=404, detail="assessment_not_found") from exc
    except UnauthorizedAccess as exc:
        raise HTTPException(status_code=403, detail="invalid_assessment_token") from exc
    except InvalidAction as exc:
        raise HTTPException(status_code=422, detail="manual_price_not_found") from exc
    except HitlStoreError as exc:
        raise HTTPException(status_code=500, detail="review_store_unavailable") from exc
    return {"assessment_id": assessment_id, **result}


@app.post("/v3/assessment/{assessment_id}/review", response_model=ReviewResponse)
def hybrid_review_assessment(
    assessment_id: str,
    request: Request,
    action: dict[str, Any] = Body(...),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_assessment_token: str | None = Header(default=None, alias="X-Assessment-Token"),
):
    # Feature flag / auth checks run before body validation so a disabled
    # experimental API never leaks validation behaviour.
    _require_enabled()
    _require_api_key(x_api_key)
    _enforce_rate_limit(request)
    if not x_assessment_token:
        raise HTTPException(status_code=403, detail="assessment_token_required")
    try:
        parsed_action = ReviewAction.model_validate(action)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail="invalid_review_action") from exc
    try:
        entry = add_action(
            assessment_id,
            parsed_action.model_dump(exclude_none=False),
            x_assessment_token,
            store_dir=hitl_store_dir(),
        )
    except AssessmentNotFound as exc:
        raise HTTPException(status_code=404, detail="assessment_not_found") from exc
    except UnauthorizedAccess as exc:
        raise HTTPException(status_code=403, detail="invalid_assessment_token") from exc
    except InvalidAction as exc:
        # InvalidAction messages are internal controlled codes; keep generic.
        raise HTTPException(status_code=422, detail="invalid_review_action") from exc
    except HitlStoreError as exc:
        raise HTTPException(status_code=500, detail="review_store_unavailable") from exc

    try:
        original = HybridAssessmentResponse.model_validate(entry["ai_result"])
        final = HybridAssessmentResponse.model_validate(entry["final"])
    except ValidationError as exc:
        raise HTTPException(status_code=500, detail="corrupted_assessment") from exc
    return ReviewResponse(
        assessment_id=assessment_id,
        original_ai_result=original,
        corrections=entry.get("corrections") or [],
        final_assessment=final,
        meta=entry.get("meta") or {},
        revision=int(entry.get("revision") or 0),
    )
