# FastAPI inference service (CPU). The checkpoint is mounted or pulled from the Hub at runtime.
#   docker build -t vn-food-api .
#   docker run -p 8000:8000 -v ./checkpoints:/app/checkpoints vn-food-api          # local checkpoint
#   docker run -p 8000:8000 -e MODEL_SOURCE=hub vn-food-api                         # from Hugging Face Hub
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY api/ api/
COPY configs/ configs/

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
