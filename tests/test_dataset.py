import pytest
from PIL import Image

import src.dataset as dataset
from src.dataset import FoodDataset


def _flaky_open(fail_times: int):
    real_open, calls = Image.open, {"n": 0}

    def fake(path, *a, **kw):
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise OSError("broken data stream when reading image file")
        return real_open(path, *a, **kw)
    return fake


def test_load_retries_transient_error(tmp_path, monkeypatch):
    p = tmp_path / "a.jpg"
    Image.new("RGB", (8, 8)).save(p)
    monkeypatch.setattr(dataset.Image, "open", _flaky_open(fail_times=1))
    assert FoodDataset._load(p).size == (8, 8)


def test_load_persistent_error_raises_with_path(tmp_path, monkeypatch):
    p = tmp_path / "b.jpg"
    Image.new("RGB", (8, 8)).save(p)
    monkeypatch.setattr(dataset.Image, "open", _flaky_open(fail_times=2))
    with pytest.raises(OSError, match="b.jpg"):
        FoodDataset._load(p)
