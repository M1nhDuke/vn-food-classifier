import io

import pytest
from PIL import Image

from app.images import MAX_SIDE, shrink


def _encode(img: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_shrink_large_jpeg_and_keeps_small_png():
    assert max(shrink(_encode(Image.new("RGB", (4000, 3000), (200, 100, 50)), "JPEG")).size) == MAX_SIDE
    small = shrink(_encode(Image.new("RGBA", (300, 200)), "PNG"))
    assert small.size == (300, 200) and small.mode == "RGB"


@pytest.mark.parametrize("data", [_encode(Image.new("1", (10_000, 6_000)), "PNG"), b"not an image"])
def test_shrink_rejects_oversized_and_invalid(data):
    with pytest.raises(ValueError):
        shrink(data)
