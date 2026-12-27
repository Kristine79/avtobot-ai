from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import app

client = TestClient(app)


def image_bytes(width=800, height=600, fmt="JPEG"):
    buffer = BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format=fmt)
    return buffer.getvalue()


def assess(data, name="photo.jpg", mime="image/jpeg"):
    return client.post(
        "/v2/assessment/photo", files={"photo": (name, data, mime)}
    )


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["engine"] == "langgraph"


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_valid_photo_never_fabricates_damage_or_prices(fmt):
    response = assess(image_bytes(fmt=fmt))
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "detector_unavailable"
    assert result["photo"]["format"] == fmt
    assert result["findings"] is None
    assert result["repair_cost"] is None
    assert result["steps"] == ["quality_gate", "detector_not_configured"]


def test_low_resolution_routes_away_from_detector():
    response = assess(image_bytes(320, 240))
    assert response.status_code == 200
    assert response.json()["status"] == "needs_new_photo"
    assert response.json()["steps"] == ["quality_gate", "request_new_photo"]
    assert response.json()["repair_cost"] is None


def test_portrait_photo_passes_resolution_check():
    response = assess(image_bytes(480, 640))
    assert response.json()["status"] == "detector_unavailable"


@pytest.mark.parametrize("data", [b"", b"not an image", b"GIF89a"])
def test_reject_invalid_image(data):
    assert assess(data).status_code == 422


def test_reject_fake_content_type():
    assert assess(b"fake", name="car.jpg", mime="image/jpeg").status_code == 422


def test_reject_large_upload():
    assert assess(b"x" * (3 * 1024 * 1024 + 1)).status_code == 413


def test_missing_photo():
    assert client.post("/v2/assessment/photo").status_code == 422
