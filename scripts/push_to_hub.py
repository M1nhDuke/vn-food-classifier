"""Upload the best checkpoint, config, metrics and a model card to the Hugging Face Hub.

Run:  python scripts/push_to_hub.py            # needs HF_TOKEN in .env
      python scripts/push_to_hub.py --dry-run  # only build hub_upload/ locally for review
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from src.inference import display_name  # noqa: E402

GITHUB_URL = "https://github.com/M1nhDuke/vn-food-classifier"


def model_card(repo_id: str, cfg: dict, metrics: dict) -> str:
    per_class = sorted(metrics["per_class"].items(), key=lambda kv: kv[1]["f1-score"])
    worst = ", ".join(f"{display_name(n)} ({v['f1-score']:.2f})" for n, v in per_class[:5])
    rows = "\n".join(f"| {display_name(n)} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1-score']:.3f} | {int(v['support'])} |"
                     for n, v in sorted(metrics["per_class"].items()))
    return f"""---
license: mit
library_name: timm
pipeline_tag: image-classification
tags: [image-classification, timm, pytorch, vietnamese-food, food-recognition]
metrics: [accuracy, f1]
---

# vn-food-classifier: {cfg['model_name']} fine-tuned on 30VNFoods

Classifies a photo of a dish into one of **30 Vietnamese dishes** (Phở, Bánh mì, Bún bò Huế, Cơm tấm, …).
Code, training pipeline, FastAPI service and Streamlit demo: [{GITHUB_URL}]({GITHUB_URL}).

## Results (official 30VNFoods test split, {metrics['num_images']:,} images)

| Metric | Value |
|---|---|
| Accuracy | **{metrics['accuracy']:.4f}** |
| Macro-F1 | **{metrics['macro_f1']:.4f}** |
| Weighted-F1 | {metrics['weighted_f1']:.4f} |
| Validation macro-F1 (checkpoint selection) | {metrics['val_f1']:.4f} (epoch {metrics['best_epoch']}) |
| Parameters | {metrics['params_m']:.2f} M |
| Latency (batch 1, {metrics['device']}) | {metrics['latency_ms']:.1f} ms |

![Confusion matrix](confusion_matrix.png)
![Training curves](training_curves.png)

<details><summary>Per-class metrics</summary>

| Dish | Precision | Recall | F1 | Support |
|---|---|---|---|---|
{rows}

</details>

## Model

- Backbone: `{cfg['model_name']}` (timm), ImageNet-pretrained, new 30-way linear head.
- Input: RGB {cfg['img_size']}×{cfg['img_size']}, resize to {int(cfg['img_size'] / 0.875)} then center crop, ImageNet mean/std normalization.
- Training: stage 1 trains only the head with the backbone frozen; stage 2 fine-tunes the whole network.
  AdamW, cosine schedule with warmup, label smoothing 0.1, bf16 mixed precision, early stopping on validation macro-F1.
- Hardware: NVIDIA RTX PRO 2000 Blackwell (laptop, 8 GB).

## Dataset

[30VNFoods](https://www.kaggle.com/datasets/quandang/vietnamese-foods) (MIT): 25,136 web images in 30 classes, with the
official Train / Validate / Test split (17,581 / 2,515 / 5,040) used as is.

## Usage

```python
import json, timm, torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms as T

repo = "{repo_id}"
cfg = json.load(open(hf_hub_download(repo, "config.json"), encoding="utf-8"))
ckpt = torch.load(hf_hub_download(repo, "best_model.pth"), map_location="cpu", weights_only=False)
model = timm.create_model(cfg["model_name"], pretrained=False, num_classes=len(cfg["class_names"]))
model.load_state_dict(ckpt["model_state_dict"]); model.eval()

tf = T.Compose([T.Resize(int(cfg["img_size"] / 0.875)), T.CenterCrop(cfg["img_size"]),
                T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
x = tf(Image.open("pho.jpg").convert("RGB")).unsqueeze(0)
probs = model(x).softmax(1)[0]
for p, i in zip(*probs.topk(3)):
    print(cfg["display_names"][i], f"{{p:.1%}}")
```

Or with the project's `Predictor` (from the GitHub repo): `MODEL_SOURCE=hub python -c "from src.inference import Predictor; print(Predictor().predict(open('pho.jpg','rb').read()))"`.

## Limitations

- Only knows these 30 dishes: any other food (or non-food) image is still mapped to one of them. Check the confidence score;
  the demo warns below 50%.
- Weakest classes on the test set: {worst}. Visually similar dishes (e.g. bánh chưng / bánh tét, bún riêu / bún bò Huế) are the main source of errors.
- Web-scraped training images: some are noisy (people, text, multiple dishes) and the style is biased toward
  restaurant/blog photos rather than everyday phone photos.
- Not suitable for dietary, allergy or medical decisions.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pth")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--repo-id", default=None, help="defaults to HF_REPO_ID or M1nhDuke/vn-food-classifier")
    parser.add_argument("--dry-run", action="store_true", help="build hub_upload/ but do not upload")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    repo_id = args.repo_id or os.getenv("HF_REPO_ID", "M1nhDuke/vn-food-classifier")

    ckpt_path, reports = ROOT / args.checkpoint, ROOT / args.reports_dir
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    metrics = json.loads((reports / "metrics.json").read_text(encoding="utf-8"))
    cfg = {"model_name": ckpt["model_name"], "class_names": ckpt["class_names"],
           "display_names": [display_name(n) for n in ckpt["class_names"]],
           "img_size": ckpt["img_size"], "mean": IMAGENET_MEAN, "std": IMAGENET_STD}

    stage = ROOT / "hub_upload"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    shutil.copy(ckpt_path, stage / "best_model.pth")
    for name in ["metrics.json", "confusion_matrix.png", "training_curves.png"]:
        shutil.copy(reports / name, stage / name)
    (stage / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    (stage / "README.md").write_text(model_card(repo_id, cfg, metrics), encoding="utf-8")
    print(f"Prepared {stage}: {sorted(p.name for p in stage.iterdir())}")
    if args.dry_run:
        return

    token = os.getenv("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set. Copy .env.example to .env and add a write token.")
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=str(stage), commit_message="Upload vn-food-classifier model")
    print(f"Uploaded to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
