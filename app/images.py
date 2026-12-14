"""Upload preprocessing for the Streamlit UI (kept apart from the page so it can be unit-tested)."""
import io

from PIL import Image, UnidentifiedImageError

MAX_SIDE = 1024
MAX_PIXELS = 50_000_000  # same cap as the API


def shrink(data: bytes) -> Image.Image:
    """Decode an upload at most MAX_SIDE px wide/high. The model only sees 256 px, and full-size
    decodes in both UI and API don't fit a 512 MB free instance. Raises ValueError for bad input."""
    try:
        img = Image.open(io.BytesIO(data))  # header only
        if img.width * img.height > MAX_PIXELS:
            raise ValueError(f"Image resolution too large (max {MAX_PIXELS // 1_000_000} megapixels).")
        img.draft("RGB", (MAX_SIDE, MAX_SIDE))  # JPEG: decode at reduced scale
        img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError("This file is not a valid image or is corrupted.")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img
