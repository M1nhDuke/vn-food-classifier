# 🍜 vn-food-classifier

This is a personal project for the course "From Poc to Prod", part of the module "Advanced ML", MDE5, EPF École d'ingénieur, Montpellier campus, France

**Vietnamese food recognition from images.** Upload or take a photo of a dish and get the dish name, a confidence
score and the top-3 predictions, for 30 Vietnamese dishes (Phở, Bánh mì, Bún bò Huế, Cơm tấm, …).

End-to-end project: a fine-tuned **timm** CNN → a **FastAPI** inference service → a **Streamlit** web UI, with the
model published on the **Hugging Face Hub**.

[![Model on HF](https://img.shields.io/badge/🤗%20Model-M1nhDuke%2Fvn--food--classifier-yellow)](https://huggingface.co/M1nhDuke/vn-food-classifier)

![Streamlit demo: a photo of phở is recognized as Phở with 89.3% confidence, with a top-3 bar chart](reports/demo.png)

*The Streamlit UI calling the FastAPI service (a test-set image of phở; 89.3% confidence, top-3: Phở, Bún bò Huế, Hủ tiếu).*

## Architecture

```mermaid
flowchart LR
    U([User]) -->|upload / camera photo| S[Streamlit UI<br/>app/streamlit_app.py]
    S -->|POST /predict<br/>multipart image| A[FastAPI<br/>api/main.py]
    S -->|GET /health, /classes| A
    A -->|Predictor.predict| P[Predictor<br/>src/inference.py]
    P --> M[(best_model.pth<br/>timm efficientnet_b0)]
    H[(Hugging Face Hub<br/>M1nhDuke/vn-food-classifier)] -.->|MODEL_SOURCE=hub<br/>hf_hub_download| P
```

The model is loaded **once** at API startup (FastAPI `lifespan`). The Streamlit app never touches the model; it only
talks to the API over HTTP (`API_URL`). In deployment both run in one container (see *Deploy on Render*).

## Dataset

[30VNFoods](https://www.kaggle.com/datasets/quandang/vietnamese-foods) (MIT license): 25,136 JPEG images of 30
Vietnamese dishes, collected from the web. The dataset ships with an official split, which is used as is:

| Split | Images | Share |
|---|---|---|
| Train | 17,581 | 69.9% |
| Validate | 2,515 | 10.0% |
| Test | 5,040 | 20.1% |

Classes are moderately imbalanced (310 to 1,071 training images per class, 3.5×), so checkpoints are selected by
**validation macro-F1** rather than accuracy. All images were fully decoded once; none are unreadable. See
[`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

![Class distribution](reports/eda_class_distribution.png)

## Model & training

- **Backbone:** `efficientnet_b0` (timm, ImageNet-pretrained), with a new 30-way head. `convnext_tiny` and `resnet50`
  are a one-line config switch.
- **Two-stage fine-tuning:** stage 1 trains only the head with the backbone frozen (3 epochs, lr 1e-3); stage 2
  fine-tunes the whole network (up to 25 epochs, lr 2e-4).
- AdamW (wd 0.05), linear warmup + cosine schedule (per step), label smoothing 0.1, bf16 mixed precision,
  early stopping on val macro-F1 (patience 5), fixed seed.
- **Augmentation:** RandomResizedCrop(224), horizontal flip, ColorJitter, ±10° rotation. Eval: Resize(256) +
  CenterCrop(224). ImageNet normalization.
- All hyperparameters live in [`configs/config.yaml`](configs/config.yaml).

## Results

Evaluated on the official **test split (5,040 images)** with `checkpoints/best_model.pth`
(efficientnet_b0, best validation macro-F1 at epoch 12; early stopping ended training after epoch 17).

| Metric | Validation | Test |
|---|---|---|
| Accuracy | 0.8740 | **0.8637** |
| Macro-F1 | 0.8732 | **0.8649** |
| Weighted-F1 | – | 0.8635 |

| Model | Params | Latency (batch 1, RTX PRO 2000) | Training time |
|---|---|---|---|
| efficientnet_b0 | 4.05 M | 6.5 ms (≈12 ms end-to-end via API) | ≈22 min (17 epochs) |

**Per class:** best are Bún đậu mắm tôm (F1 0.957), Cơm tấm (0.955) and Xôi xéo (0.947); weakest are Bánh canh (0.703),
Hủ tiếu (0.713) and Phở (0.757). Most errors are between similar noodle soups: Phở → Bún bò Huế (11% of Phở
images), Bún riêu → Bún bò Huế (10%), Bánh canh → Hủ tiếu (10%), plus Bánh tét → Bánh chưng (8%). Full report:
[`reports/classification_report.txt`](reports/classification_report.txt).

![Confusion matrix](reports/confusion_matrix.png)

![Training curves](reports/training_curves.png)

Validation F1 jumps from 0.50 to 0.72 on the first epoch after unfreezing the backbone, then plateaus around 0.87
while training F1 keeps rising toward 0.99. Early stopping ends the run there.

## Project structure

```
vn-food-classifier/
├── configs/            # config.yaml (+ convnext_tiny.yaml, resnet50.yaml for comparison)
├── data/               # dataset + split CSVs (gitignored)
├── checkpoints/        # best_model.pth, last_model.pth (gitignored)
├── notebooks/01_eda.ipynb
├── scripts/
│   ├── download_data.sh    # Kaggle download
│   ├── start.sh            # container entrypoint: API on :8000 + Streamlit on $PORT
│   └── push_to_hub.py      # upload model + model card to HF Hub
├── src/
│   ├── config.py       # loads config.yaml
│   ├── dataset.py      # split CSVs, Dataset, DataLoaders
│   ├── transforms.py   # train/eval image transforms (shared with inference)
│   ├── model.py        # build_model() via timm, backbone freezing
│   ├── train.py        # two-stage training loop, checkpoints, curves
│   ├── evaluate.py     # test metrics, report, confusion matrix, latency
│   ├── inference.py    # Predictor (shared by API and model card snippet)
│   └── utils.py        # seeding, logging, metrics
├── api/                # FastAPI app + Pydantic schemas
├── app/                # Streamlit UI (+ images.py: upload downscaling)
├── tests/              # pytest: dataset, Predictor, API
├── reports/            # metrics.json, confusion matrix, curves, EDA figures
├── requirements.txt      # full dev/training environment
├── requirements-api.txt  # API runtime deps (Docker image)
├── requirements-ui.txt   # UI runtime deps (Docker image)
├── Dockerfile            # one image: API + UI (scripts/start.sh)
└── render.yaml           # Render Blueprint (one free web service)
```

## Setup

Requires Python 3.10+ (developed on 3.12). For an NVIDIA **Blackwell** GPU (RTX 50xx / RTX PRO Blackwell) you need a
PyTorch build for **CUDA 12.8+**:

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate

# 1) PyTorch with CUDA 12.8 (drop --index-url for a CPU-only install)
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
# 2) everything else
pip install -r requirements.txt

python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 1. Get the data

Create a Kaggle API token (kaggle.com → Settings → API → *Create New Token*) and save it as
`~/.kaggle/access_token` (or the legacy `~/.kaggle/kaggle.json`). Then:

```bash
bash scripts/download_data.sh          # → data/30VNFoods/Images/{Train,Validate,Test}/<class>/*.jpg
python -m src.dataset                  # scan images, write data/splits/*.csv, print one batch
```

### 2. Train

```bash
python -m src.train --config configs/config.yaml --smoke 20   # quick smoke test (writes to logs/smoke)
python -m src.train --config configs/config.yaml              # full run → checkpoints/best_model.pth
```

Logs go to `logs/train_<model>.log`; curves to `reports/training_curves.png`.

### 3. Evaluate

```bash
python -m src.evaluate --checkpoint checkpoints/best_model.pth
```

Writes `reports/metrics.json`, `reports/classification_report.txt` and `reports/confusion_matrix.png`.

### 4. Run the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

| Endpoint | Description |
|---|---|
| `GET /` | API info |
| `GET /health` | status, model loaded, device, model name |
| `GET /classes` | the 30 classes with Vietnamese display names |
| `POST /predict?top_k=3` | multipart `file` (jpg/jpeg/png/webp, ≤ 10 MB) → label, display name, confidence, top-k, inference time |

```bash
curl -F "file=@pho.jpg;type=image/jpeg" "http://localhost:8000/predict?top_k=3"
```

Interactive docs: http://localhost:8000/docs. To load the model from the Hub instead of a local file, set
`MODEL_SOURCE=hub` (see `.env.example`).

### 5. Run the UI

```bash
streamlit run app/streamlit_app.py     # uses API_URL, default http://localhost:8000
```

### Docker (API + UI in one container)

```bash
docker build -t vn-food .
docker run -p 8501:8501 -p 8000:8000 vn-food     # UI: http://localhost:8501, API docs: http://localhost:8000/docs
```

[`scripts/start.sh`](scripts/start.sh) starts FastAPI on port 8000 and Streamlit on `$PORT` (default 8501); the UI
calls the API at `API_URL=http://127.0.0.1:8000`. If either process exits, the container stops so the host restarts
it. The model checkpoint is downloaded from the Hugging Face Hub at startup (`MODEL_SOURCE=hub`).

### Deploy on Render (one free web service)

[`render.yaml`](render.yaml) defines a single free **Docker** web service. Render routes its public URL to Streamlit
(`$PORT`); the API is only reachable inside the container. Use **New → Blueprint** with this repo, or an existing
Docker web service on this repo with **Health Check Path** `/_stcore/health`.

Fitting both processes in the free plan's 512 MB took three measures: the API imports nothing beyond
torch/timm/FastAPI; the UI decodes uploads at most 1024 px (`app/images.py`) and draws the top-3 chart in plain HTML
instead of `st.bar_chart` (which loads pandas/pyarrow/altair, ~100 MB); uploads are capped at 10 MB / 50 MP.

Tested locally with the free-tier limits (512 MB RAM, 0.1 CPU): about 350 MB at idle, 430–470 MB after 8–24 uploads
through the UI, no out-of-memory kill; ready about 50 s after start; about 0.2 s per prediction. Free services sleep
after 15 minutes without traffic, and the first visit afterwards takes about a minute.

### 6. Tests

```bash
pytest -q
```

Tests use a tiny untrained checkpoint, so they run without the dataset or a GPU.

### 7. Push the model to Hugging Face

```bash
cp .env.example .env        # set HF_TOKEN to a *write* token
python scripts/push_to_hub.py --dry-run   # build hub_upload/ and review the model card
python scripts/push_to_hub.py
```

## Hardware

Trained on a laptop with an **NVIDIA RTX PRO 2000 Blackwell** (8 GB VRAM), CUDA 12.8, PyTorch 2.11, bf16 AMP.

## Future work

- Test-time augmentation and model ensembling.
- Out-of-distribution rejection ("not one of the 30 dishes") instead of only a low-confidence warning.
- More classes and more phone-camera photos (the dataset is web images).
- ONNX / TorchScript export and a quantized CPU model for cheaper serving.
- Hugging Face Space demo.

## License

MIT, see [LICENSE](LICENSE). The 30VNFoods dataset is MIT-licensed by its author.
