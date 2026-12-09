#!/usr/bin/env bash
# Download 30VNFoods from Kaggle into data/30VNFoods.
# Auth: put your Kaggle API token in ~/.kaggle/access_token (or legacy ~/.kaggle/kaggle.json).
set -euo pipefail

DATASET="${KAGGLE_DATASET:-quandang/vietnamese-foods}"
OUT_DIR="$(cd "$(dirname "$0")/.." && pwd)/data/30VNFoods"

mkdir -p "$OUT_DIR"
kaggle datasets download -d "$DATASET" -p "$OUT_DIR" --unzip
echo "Downloaded $DATASET to $OUT_DIR"
