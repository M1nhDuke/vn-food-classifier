# FastAPI inference service (CPU). By default the checkpoint is downloaded from the Hugging Face Hub at startup.
#   docker build -t vn-food-api .
#   docker run -p 8000:8000 vn-food-api                                                        # model from the Hub
#   docker run -p 8000:8000 -e MODEL_SOURCE=local -v ./checkpoints:/app/checkpoints vn-food-api # local checkpoint
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MODEL_SOURCE=hub HF_REPO_ID=M1nhDuke/vn-food-classifier \
    OMP_NUM_THREADS=1

COPY requirements-api.txt .
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY api/ api/

EXPOSE 8000
# Render (and similar hosts) pass the port in $PORT; default to 8000 locally.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
