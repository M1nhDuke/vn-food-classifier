"""Dataset, DataLoaders and transforms for 30VNFoods.

Layout (official split shipped with the dataset):
    data/30VNFoods/Images/{Train,Validate,Test}/<class name>/*.jpg

`python -m src.dataset` scans the images, drops unreadable ones, writes
data/splits/{train,val,test}.csv (path,label,width,height) and prints one batch.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.config import DEFAULT_CONFIG, load_config
from src.utils import get_logger

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLIT_DIRS = {"train": "Train", "val": "Validate", "test": "Test"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

log = get_logger(__name__)


def build_transforms(img_size: int, train: bool) -> T.Compose:
    """Train: random crop/flip/jitter/rotation. Eval: resize + center crop."""
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2, 0.05),
            T.RandomRotation(10),
            *norm,
        ])
    return T.Compose([T.Resize(int(img_size / 0.875)), T.CenterCrop(img_size), *norm])


def _probe(path: Path) -> tuple[int, int] | None:
    """Fully decode the image; return (width, height) or None if unreadable."""
    try:
        with Image.open(path) as im:
            im.load()
            return im.size
    except (OSError, SyntaxError, ValueError):
        return None


def build_split_csvs(data_dir: str | Path, splits_dir: str | Path) -> None:
    """Scan each split folder, skip+log corrupt images, write one CSV per split."""
    images_root = Path(data_dir) / "Images"
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split, folder in SPLIT_DIRS.items():
        files = sorted(p for p in (images_root / folder).rglob("*") if p.suffix.lower() in IMG_EXTS)
        with ThreadPoolExecutor(16) as pool:
            sizes = list(pool.map(_probe, files))
        rows, bad = [], []
        for p, size in zip(files, sizes):
            if size is None:
                bad.append(p)
                continue
            rows.append({"path": p.relative_to(data_dir).as_posix(), "label": p.parent.name,
                         "width": size[0], "height": size[1]})
        for p in bad:
            log.warning("Skipping unreadable image: %s", p)
        pd.DataFrame(rows).to_csv(splits_dir / f"{split}.csv", index=False)
        log.info("%s: %d images kept, %d skipped", split, len(rows), len(bad))


class FoodDataset(Dataset):
    """Images listed in a split CSV; labels mapped through `class_names`."""

    def __init__(self, csv_path: str | Path, data_dir: str | Path, class_names: list[str], transform=None):
        df = pd.read_csv(csv_path)
        self.paths = [Path(data_dir) / p for p in df["path"]]
        idx = {c: i for i, c in enumerate(class_names)}
        self.targets = [idx[c] for c in df["label"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        img = self._load(self.paths[i])
        return (self.transform(img) if self.transform else img), self.targets[i]

    @staticmethod
    def _load(path: Path) -> Image.Image:
        # All images pass a full decode in build_split_csvs, but on Windows a read occasionally fails
        # transiently ("broken data stream", not reproducible). Retry once; a persistent failure still raises.
        for attempt in (1, 2):
            try:
                with Image.open(path) as im:
                    return im.convert("RGB")
            except OSError as e:
                if attempt == 2:
                    raise OSError(f"Cannot read image {path}: {e}") from e
                log.warning("Transient read error on %s (%s), retrying", path, e)


def get_class_names(splits_dir: str | Path) -> list[str]:
    return sorted(pd.read_csv(Path(splits_dir) / "train.csv")["label"].unique())


def build_dataloaders(cfg: dict) -> tuple[dict[str, DataLoader], list[str]]:
    """Return {'train','val','test'} loaders and the sorted class names. Builds CSVs if missing."""
    paths, img_size = cfg["paths"], cfg["data"]["img_size"]
    if not all((Path(paths["splits_dir"]) / f"{s}.csv").exists() for s in SPLIT_DIRS):
        build_split_csvs(paths["data_dir"], paths["splits_dir"])
    class_names = get_class_names(paths["splits_dir"])
    workers = cfg["data"]["num_workers"]
    loaders = {}
    for split in SPLIT_DIRS:
        train = split == "train"
        ds = FoodDataset(Path(paths["splits_dir"]) / f"{split}.csv", paths["data_dir"], class_names,
                         build_transforms(img_size, train))
        loaders[split] = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=train, drop_last=train,
                                    num_workers=workers, pin_memory=torch.cuda.is_available(),
                                    persistent_workers=workers > 0)
    return loaders, class_names


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--rebuild", action="store_true", help="rescan images and rewrite split CSVs")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.rebuild:
        build_split_csvs(cfg["paths"]["data_dir"], cfg["paths"]["splits_dir"])
    loaders, classes = build_dataloaders(cfg)
    log.info("%d classes: %s", len(classes), classes)
    for split, dl in loaders.items():
        log.info("%s: %d images, %d batches", split, len(dl.dataset), len(dl))
    x, y = next(iter(loaders["train"]))
    log.info("train batch: x=%s %s, y=%s, x range [%.2f, %.2f]", tuple(x.shape), x.dtype, tuple(y.shape), x.min(), x.max())
