import torch
from PIL import Image

from src.inference import Predictor, display_name
from tests.conftest import CLASSES


def test_predict_pil_and_bytes(dummy_checkpoint, image_bytes):
    p = Predictor(dummy_checkpoint, device=torch.device("cpu"))
    for img in (Image.new("RGB", (50, 80)), image_bytes):
        out = p.predict(img, top_k=3)
        assert out["label"] in CLASSES
        assert len(out["top_k"]) == 3
        assert out["top_k"][0]["label"] == out["label"]
        confs = [t["confidence"] for t in out["top_k"]]
        assert confs == sorted(confs, reverse=True) and abs(sum(confs) - 1) < 1e-4


def test_top_k_clamped_to_num_classes(dummy_checkpoint):
    out = Predictor(dummy_checkpoint, device=torch.device("cpu")).predict(Image.new("L", (64, 64)), top_k=10)
    assert len(out["top_k"]) == len(CLASSES)


def test_display_name():
    assert display_name("Pho") == "Phở"
    assert display_name("bun_bo_hue") == "Bún bò Huế"
    assert display_name("Unknown dish") == "Unknown dish"
