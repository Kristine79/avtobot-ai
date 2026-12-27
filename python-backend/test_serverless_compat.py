from io import BytesIO

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from app import app
from photo import MAX_UPLOAD_BYTES


client = TestClient(app)


def image_bytes(width=800, height=600, fmt="JPEG"):
    buf = BytesIO()
    Image.new("RGB", (width, height), "white").save(buf, format=fmt)
    return buf.getvalue()


def test_entrypoint_is_fastapi_app_named_app():
    # Vercel Python runtime looks for a top-level `app` (ASGI/WSGI) in app.py.
    assert isinstance(app, FastAPI)


def test_expected_routes_exist():
    paths = {route.path for route in app.routes}
    assert "/health" in paths
    assert "/v2/assessment/photo" in paths


def test_health_contract_is_stable():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["engine"] == "langgraph"
    assert "detector" in body


def test_stateless_between_requests():
    payload = image_bytes()
    r1 = client.post("/v2/assessment/photo", files={"photo": ("a.jpg", payload, "image/jpeg")})
    r2 = client.post("/v2/assessment/photo", files={"photo": ("b.jpg", payload, "image/jpeg")})
    assert r1.status_code == r2.status_code == 200
    assert r1.json() == r2.json()


def test_oversize_limit_is_3mb():
    r = client.post(
        "/v2/assessment/photo",
        files={"photo": ("big.jpg", b"x" * (MAX_UPLOAD_BYTES + 1), "image/jpeg")},
    )
    assert r.status_code == 413


def test_invalid_small_payload_is_422_not_413():
    # Under size limit but not a real image -> validation error, not payload-too-large.
    r = client.post("/v2/assessment/photo", files={"photo": ("bad.jpg", b"not-an-image", "image/jpeg")})
    assert r.status_code == 422


def test_wrong_method_returns_405():
    assert client.get("/v2/assessment/photo").status_code == 405


def test_unknown_path_returns_404():
    assert client.get("/nope").status_code == 404


def test_openapi_schema_exposed():
    # Useful for Vercel deployment smoke checks and client generation.
    r = client.get("/openapi.json")
    assert r.status_code == 200
    schema = r.json()
    assert "/v2/assessment/photo" in schema["paths"]
