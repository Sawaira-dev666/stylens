import os
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

os.environ["DATABASE_URL"] = "sqlite:///./test_stylelens.db"
os.environ["YOLO_WEIGHTS"] = "no-weights-for-api-tests"  # force the demo detector so results do not depend on weights/best.pt
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.db import engine  # noqa: E402
from app.main import app  # noqa: E402


def make_image() -> bytes:
    """Synthetic 'person': navy top, light-blue trousers, white shoes on a light background."""
    img = np.full((600, 400, 3), 235, np.uint8)
    img[130:330, 120:280] = (30, 40, 110)     # RGB navy-ish top
    img[330:540, 130:270] = (150, 190, 230)   # light blue bottoms
    img[540:590, 130:270] = (250, 250, 250)   # shoes
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return buf.tobytes()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c
    engine.dispose()  # Windows cannot delete a SQLite file while pooled connections still hold it open
    if os.path.exists("test_stylelens.db"):
        try:
            os.remove("test_stylelens.db")
        except PermissionError:
            pass


def auth(client, email="a@example.com"):
    r = client.post("/auth/register", json={"email": email, "password": "supersecret1"})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_auth_flow(client):
    auth(client, "flow@example.com")
    assert client.post("/auth/register", json={"email": "flow@example.com", "password": "supersecret1"}).status_code == 409
    assert client.post("/auth/login", json={"email": "flow@example.com", "password": "wrongpass12"}).status_code == 401
    ok = client.post("/auth/login", json={"email": "flow@example.com", "password": "supersecret1"})
    assert ok.status_code == 200
    assert client.get("/scans").status_code == 401


def test_scan_pipeline_and_isolation(client):
    h1 = auth(client, "u1@example.com")
    r = client.post("/scans", headers=h1, files={"file": ("o.png", make_image(), "image/png")}, data={"occasion": "office"})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["detections"] and all(len(d["box"]) == 4 for d in body["detections"])
    assert all(d["hex"].startswith("#") for d in body["detections"])
    assert body["advice"] and body["latency_ms"]["total"] > 0
    sid = body["id"]
    assert client.get(f"/scans/{sid}/image", headers=h1).headers["content-type"] == "image/jpeg"
    assert client.post(f"/scans/{sid}/feedback", headers=h1, json={"rating": 1}).status_code == 200
    assert client.get("/scans?q=office", headers=h1).json()["total"] >= 0
    assert client.get("/scans/export?format=csv", headers=h1).status_code == 200
    # another user must not see it
    h2 = auth(client, "u2@example.com")
    assert client.get(f"/scans/{sid}", headers=h2).status_code == 404
    assert client.delete(f"/scans/{sid}", headers=h1).status_code == 204


def test_upload_validation(client):
    h = auth(client, "v@example.com")
    assert client.post("/scans", headers=h, files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 415
    assert client.post("/scans", headers=h, files={"file": ("x.png", b"notanimage", "image/png")}).status_code == 400


def test_models_endpoints(client):
    r = client.get("/models")
    assert r.status_code == 200
    body = r.json()
    ids = {m["id"] for m in body["models"]}
    assert {"detector", "colour", "stylist", "segmentation"} <= ids
    det = next(m for m in body["models"] if m["id"] == "detector")
    assert det["status"].startswith("Demo")            # tests force the demo detector
    rep = client.get("/models/detector/report").json()
    assert "available" in rep and "training_curve" in rep
    assert "weights" not in rep or "path" not in (rep.get("evaluation") or {}).get("weights", {})


def test_scan_image_is_never_cached_and_ids_are_not_reused(client):
    h = auth(client, "cache@example.com")
    r = client.post("/scans", headers=h, files={"file": ("a.png", make_image(), "image/png")}, data={"occasion": "casual"})
    assert r.status_code == 201, r.text
    first = r.json()["id"]
    img = client.get(f"/scans/{first}/image", headers=h)
    assert "no-store" in img.headers["cache-control"] and "max-age" not in img.headers["cache-control"]
    assert client.delete(f"/scans/{first}", headers=h).status_code == 204
    second = client.post("/scans", headers=h, files={"file": ("b.png", make_image(), "image/png")}, data={"occasion": "casual"}).json()["id"]
    assert second != first          # with plain SQLite rowids the newest id is handed out again, and a cached /scans/<id>/image shows the old photo
