"""Shared fixtures: a tiny untrained checkpoint so tests run without the real model."""
import io

import pytest
import torch
from PIL import Image

from src.model import build_model

CLASSES = ["Banh mi", "Pho", "Com tam"]


@pytest.fixture(scope="session")
def dummy_checkpoint(tmp_path_factory) -> str:
    model = build_model("resnet18", len(CLASSES), pretrained=False)
    path = tmp_path_factory.mktemp("ckpt") / "dummy.pth"
    torch.save({
        "model_state_dict": model.state_dict(), "model_name": "resnet18",
        "class_names": CLASSES, "img_size": 64, "epoch": 0, "val_f1": 0.0, "val_acc": 0.0, "config": {},
    }, path)
    return str(path)


@pytest.fixture
def image_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (120, 90), (200, 120, 40)).save(buf, format="JPEG")
    return buf.getvalue()
