"""Two-stage fine-tuning: (1) frozen backbone, head only; (2) full fine-tune.

Run:   python -m src.train --config configs/config.yaml
Smoke: python -m src.train --config configs/config.yaml --smoke 20
"""
import argparse
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

from src.config import DEFAULT_CONFIG, load_config
from src.dataset import build_dataloaders
from src.inference import select_device
from src.model import build_model, set_backbone_trainable
from src.utils import compute_metrics, get_logger, set_seed

AMP_DTYPE = torch.bfloat16  # Blackwell/Ampere+ support bf16: no GradScaler needed


def warmup_cosine(optimizer, warmup_steps: int, total_steps: int) -> LambdaLR:
    """Linear warmup then cosine decay to 1% of the base LR, stepped per batch."""
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return LambdaLR(optimizer, f)


def run_epoch(model, loader, criterion, device, amp: bool, optimizer=None, scheduler=None,
              max_batches: int | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """One pass over `loader`; trains if an optimizer is given. Returns (mean loss, y_true, y_pred)."""
    train = optimizer is not None
    model.train(train)
    total_loss, n, ys, preds = 0.0, 0, [], []
    with torch.set_grad_enabled(train):
        for i, (x, y) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
            total_loss += loss.item() * len(y)
            n += len(y)
            ys.append(y.cpu())
            preds.append(logits.argmax(1).cpu())
    return total_loss / n, torch.cat(ys).numpy(), torch.cat(preds).numpy()


def plot_history(history: list[dict], path: Path) -> None:
    """Train vs val curves for loss, accuracy and macro-F1, with the stage boundary marked."""
    epochs = [h["epoch"] for h in history]
    stage2_start = next((h["epoch"] for h in history if h["stage"] == 2), None)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, title in zip(axes, ["loss", "acc", "f1"], ["Loss", "Accuracy", "Macro-F1"]):
        ax.plot(epochs, [h[f"train_{key}"] for h in history], color="#257de0", lw=2, marker="o", ms=4, label="train")
        ax.plot(epochs, [h[f"val_{key}"] for h in history], color="#f47230", lw=2, marker="o", ms=4, label="val")
        if stage2_start:
            ax.axvline(stage2_start - 0.5, color="#999999", ls="--", lw=1)
            ax.text(stage2_start - 0.4, ax.get_ylim()[1], " unfreeze", va="top", fontsize=8, color="#666666")
        ax.set(title=title, xlabel="epoch")
        ax.grid(color="#eeeeee")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def train(cfg: dict, smoke_batches: int | None = None) -> dict:
    paths, tcfg, mcfg = cfg["paths"], cfg["train"], cfg["model"]
    ckpt_dir, reports_dir = Path(paths["checkpoint_dir"]), Path(paths["reports_dir"])
    if smoke_batches:  # never overwrite real artifacts during a smoke test
        ckpt_dir = reports_dir = Path(paths["log_dir"]) / "smoke"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("train", Path(paths["log_dir"]) / f"train_{mcfg['name']}{'_smoke' if smoke_batches else ''}.log")

    set_seed(cfg["seed"])
    device = select_device()
    amp = tcfg["amp"] and device.type == "cuda"
    torch.backends.cudnn.benchmark = True
    loaders, class_names = build_dataloaders(cfg)
    model = build_model(mcfg["name"], len(class_names), mcfg["pretrained"], mcfg["drop_rate"])
    model.to(device).to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss(label_smoothing=tcfg["label_smoothing"])
    log.info("model=%s params=%.2fM device=%s amp=%s batch=%d train=%d val=%d", mcfg["name"],
             sum(p.numel() for p in model.parameters()) / 1e6, device, amp, tcfg["batch_size"],
             len(loaders["train"].dataset), len(loaders["val"].dataset))

    steps_per_epoch = min(len(loaders["train"]), smoke_batches or math.inf)
    history, best_f1, bad_epochs, epoch = [], -1.0, 0, 0
    for stage, scfg in [(1, tcfg["stage1"]), (2, tcfg["stage2"])]:
        set_backbone_trainable(model, trainable=stage == 2)
        params = [p for p in model.parameters() if p.requires_grad]
        epochs = 1 if smoke_batches else scfg["epochs"]
        optimizer = torch.optim.AdamW(params, lr=scfg["lr"], weight_decay=tcfg["weight_decay"])
        scheduler = warmup_cosine(optimizer, tcfg["warmup_epochs"] * steps_per_epoch if stage == 2 else 0,
                                  epochs * steps_per_epoch)
        log.info("stage %d: %d epochs, lr=%.1e, trainable params=%.2fM", stage, epochs, scfg["lr"],
                 sum(p.numel() for p in params) / 1e6)
        for _ in range(epochs):
            epoch += 1
            t0 = time.time()
            tr_loss, tr_y, tr_p = run_epoch(model, loaders["train"], criterion, device, amp,
                                            optimizer, scheduler, smoke_batches)
            t_train = time.time() - t0
            va_loss, va_y, va_p = run_epoch(model, loaders["val"], criterion, device, amp, max_batches=smoke_batches)
            tr, va = compute_metrics(tr_y, tr_p), compute_metrics(va_y, va_p)
            h = {"epoch": epoch, "stage": stage, "lr": optimizer.param_groups[0]["lr"],
                 "train_loss": tr_loss, "train_acc": tr["acc"], "train_f1": tr["f1"],
                 "val_loss": va_loss, "val_acc": va["acc"], "val_f1": va["f1"],
                 "epoch_time_s": time.time() - t0, "train_imgs_per_s": len(tr_y) / t_train}
            history.append(h)

            state = {"model_state_dict": model.state_dict(), "model_name": mcfg["name"],
                     "class_names": class_names, "img_size": cfg["data"]["img_size"], "epoch": epoch,
                     "val_f1": va["f1"], "val_acc": va["acc"], "config": cfg}
            torch.save(state, ckpt_dir / "last_model.pth")
            improved = va["f1"] > best_f1
            if improved:
                best_f1, bad_epochs = va["f1"], 0
                torch.save(state, ckpt_dir / "best_model.pth")
            elif stage == 2:  # early stopping only counts during full fine-tuning
                bad_epochs += 1
            log.info("ep %02d s%d | train loss %.4f acc %.4f f1 %.4f | val loss %.4f acc %.4f f1 %.4f | "
                     "%.0fs (%.0f img/s)%s", epoch, stage, tr_loss, tr["acc"], tr["f1"], va_loss, va["acc"],
                     va["f1"], h["epoch_time_s"], h["train_imgs_per_s"], "  * best" if improved else "")
            (reports_dir / "history.json").write_text(json.dumps(history, indent=2))
            plot_history(history, reports_dir / "training_curves.png")
            if stage == 2 and bad_epochs >= tcfg["patience"]:
                log.info("early stopping: no val F1 improvement for %d epochs", bad_epochs)
                break

    best = max(history, key=lambda h: h["val_f1"])
    log.info("done. best epoch %d: val_f1=%.4f val_acc=%.4f -> %s", best["epoch"], best["val_f1"],
             best["val_acc"], ckpt_dir / "best_model.pth")
    if device.type == "cuda":
        log.info("peak GPU memory: %.2f GiB", torch.cuda.max_memory_allocated() / 2**30)
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--smoke", type=int, metavar="N", help="1 epoch per stage, N batches each; writes to logs/smoke")
    args = parser.parse_args()
    train(load_config(args.config), args.smoke)
