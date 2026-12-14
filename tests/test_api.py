import pytest
from fastapi.testclient import TestClient

from tests.conftest import CLASSES


@pytest.fixture
def client(dummy_checkpoint, monkeypatch):
    monkeypatch.setenv("MODEL_SOURCE", "local")
    monkeypatch.setenv("CHECKPOINT_PATH", dummy_checkpoint)
    from api.main import app
    with TestClient(app) as c:  # context manager runs the lifespan (model load)
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] and body["num_classes"] == len(CLASSES)


def test_classes(client):
    body = client.get("/classes").json()
    assert body["count"] == len(CLASSES)
    assert {"label": "Pho", "display_name": "Phở"} in body["classes"]


def test_predict_valid(client, image_bytes):
    r = client.post("/predict?top_k=2", files={"file": ("dish.jpg", image_bytes, "image/jpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] in CLASSES and len(body["top_k"]) == 2 and body["inference_time_ms"] >= 0


def test_predict_wrong_type(client):
    r = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400 and "Unsupported" in r.json()["detail"]


def test_predict_corrupted_image(client):
    r = client.post("/predict", files={"file": ("bad.jpg", b"not really a jpeg", "image/jpeg")})
    assert r.status_code == 400


def test_predict_too_many_pixels(client):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("1", (10_000, 6_000)).save(buf, format="PNG")  # 60 MP, but only a few KB on disk
    r = client.post("/predict", files={"file": ("bomb.png", buf.getvalue(), "image/png")})
    assert r.status_code == 400 and "resolution" in r.json()["detail"]


def test_predict_too_large(client):
    r = client.post("/predict", files={"file": ("big.png", b"0" * (10 * 1024 * 1024 + 1), "image/png")})
    assert r.status_code == 400 and "too large" in r.json()["detail"]
