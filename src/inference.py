"""Predictor: load a checkpoint once, classify PIL images or raw bytes."""
import io
import os
import re
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.transforms import build_transforms
from src.model import build_model

ROOT = Path(__file__).resolve().parents[1]

# Keys are normalized class names (see `_key`), values are proper Vietnamese names.
DISPLAY_NAMES = {
    "banh_beo": "Bánh bèo", "banh_bot_loc": "Bánh bột lọc", "banh_can": "Bánh căn",
    "banh_canh": "Bánh canh", "banh_chung": "Bánh chưng", "banh_cuon": "Bánh cuốn",
    "banh_duc": "Bánh đúc", "banh_gio": "Bánh giò", "banh_khot": "Bánh khọt",
    "banh_mi": "Bánh mì", "banh_pia": "Bánh pía", "banh_tet": "Bánh tét",
    "banh_trang_nuong": "Bánh tráng nướng", "banh_xeo": "Bánh xèo",
    "bun_bo_hue": "Bún bò Huế", "bun_dau_mam_tom": "Bún đậu mắm tôm", "bun_mam": "Bún mắm",
    "bun_rieu": "Bún riêu", "bun_thit_nuong": "Bún thịt nướng", "ca_kho_to": "Cá kho tộ",
    "canh_chua": "Canh chua", "cao_lau": "Cao lầu", "chao_long": "Cháo lòng",
    "com_tam": "Cơm tấm", "goi_cuon": "Gỏi cuốn", "hu_tieu": "Hủ tiếu",
    "mi_quang": "Mì Quảng", "nem_chua": "Nem chua", "pho": "Phở", "xoi_xeo": "Xôi xéo",
}


def _key(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def display_name(label: str) -> str:
    """Vietnamese name with diacritics; falls back to the raw label."""
    return DISPLAY_NAMES.get(_key(label), label)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_checkpoint() -> Path:
    """MODEL_SOURCE=local uses CHECKPOINT_PATH; MODEL_SOURCE=hub downloads from HF_REPO_ID."""
    source = os.getenv("MODEL_SOURCE", "local")
    if source == "hub":
        from huggingface_hub import hf_hub_download
        repo = os.getenv("HF_REPO_ID", "M1nhDuke/vn-food-classifier")
        return Path(hf_hub_download(repo_id=repo, filename="best_model.pth"))
    if source != "local":
        raise ValueError(f"MODEL_SOURCE must be 'local' or 'hub', got {source!r}")
    path = Path(os.getenv("CHECKPOINT_PATH", "checkpoints/best_model.pth"))
    return path if path.is_absolute() else ROOT / path


class Predictor:
    """Wraps a trained checkpoint for single-image prediction."""

    def __init__(self, checkpoint_path: str | Path | None = None, device: torch.device | None = None):
        path = Path(checkpoint_path) if checkpoint_path else resolve_checkpoint()
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        self.device = device or select_device()
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.model_name: str = ckpt["model_name"]
        self.class_names: list[str] = ckpt["class_names"]
        self.img_size: int = ckpt["img_size"]
        self.model = build_model(self.model_name, len(self.class_names), pretrained=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()
        self.transform = build_transforms(self.img_size, train=False)

    @torch.inference_mode()
    def predict(self, image: Image.Image | bytes, top_k: int = 3) -> dict[str, Any]:
        """Return {label, display_name, confidence, top_k: [...]}."""
        if isinstance(image, bytes):
            image = Image.open(io.BytesIO(image))
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        probs = self.model(x).float().softmax(dim=1)[0]
        conf, idx = probs.topk(min(top_k, len(self.class_names)))
        top = [
            {"label": self.class_names[i], "display_name": display_name(self.class_names[i]), "confidence": float(c)}
            for c, i in zip(conf.tolist(), idx.tolist())
        ]
        return {**top[0], "top_k": top}
