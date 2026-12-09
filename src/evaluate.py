"""Evaluate a checkpoint on a split: accuracy, macro-F1, per-class report, confusion matrix, latency.

Run: python -m src.evaluate --checkpoint checkpoints/best_model.pth
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.config import DEFAULT_CONFIG, load_config
from src.dataset import FoodDataset, build_transforms
from src.inference import Predictor, display_name
from src.train import run_epoch
from src.utils import compute_metrics, get_logger


@torch.inference_mode()
def measure_latency(model: nn.Module, device: torch.device, img_size: int, runs: int = 50) -> float:
    """Mean single-image forward time in ms (fp32, after warmup)."""
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(10):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / runs * 1000


def plot_confusion(cm: np.ndarray, names: list[str], path: Path) -> None:
    """Row-normalized confusion matrix (recall per true class); labels cells >= 5%."""
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=9)
    ax.set_yticks(range(len(names)), names, fontsize=9)
    ax.set(xlabel="Predicted", ylabel="True")
    ax.set_title("Confusion matrix (row-normalized, test set)", loc="left", fontweight="bold")
    for i, j in zip(*np.where(norm >= 0.05)):
        ax.text(j, i, f"{norm[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=7,
                color="white" if norm[i, j] > 0.5 else "#191919")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="share of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def evaluate(checkpoint: str, cfg: dict, split: str = "test", out_dir: str | None = None) -> dict:
    out = Path(out_dir or cfg["paths"]["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("evaluate")
    predictor = Predictor(checkpoint)
    model, device, names = predictor.model, predictor.device, predictor.class_names

    ds = FoodDataset(Path(cfg["paths"]["splits_dir"]) / f"{split}.csv", cfg["paths"]["data_dir"], names,
                     build_transforms(predictor.img_size, train=False))
    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], num_workers=cfg["data"]["num_workers"],
                        pin_memory=device.type == "cuda")
    model.to(memory_format=torch.channels_last)
    loss, y_true, y_pred = run_epoch(model, loader, nn.CrossEntropyLoss(), device, amp=device.type == "cuda")
    m = compute_metrics(y_true, y_pred)

    dnames = [display_name(n) for n in names]
    report_txt = classification_report(y_true, y_pred, target_names=dnames, digits=4)
    report = classification_report(y_true, y_pred, target_names=names, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion(cm, dnames, out / "confusion_matrix.png")
    (out / "classification_report.txt").write_text(report_txt, encoding="utf-8")

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    metrics = {
        "model_name": predictor.model_name, "split": split, "num_images": len(ds),
        "accuracy": m["acc"], "macro_f1": m["f1"], "weighted_f1": report["weighted avg"]["f1-score"], "loss": loss,
        "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
        "latency_ms": measure_latency(model, device, predictor.img_size), "device": str(device),
        "best_epoch": ckpt["epoch"], "val_f1": ckpt["val_f1"], "val_acc": ckpt["val_acc"],
        "per_class": {n: {k: report[n][k] for k in ("precision", "recall", "f1-score", "support")} for n in names},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log.info("%s on %s (%d imgs): acc=%.4f macro-F1=%.4f latency=%.1fms\n%s", predictor.model_name, split,
             len(ds), m["acc"], m["f1"], metrics["latency_ms"], report_txt)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out-dir", help="defaults to paths.reports_dir")
    args = parser.parse_args()
    evaluate(args.checkpoint, load_config(args.config), args.split, args.out_dir)
