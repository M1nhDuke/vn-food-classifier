# One container for the whole app: Streamlit UI on $PORT (public) + FastAPI on 8000 (called by the UI).
# The model checkpoint is downloaded from the Hugging Face Hub at startup.
#   docker build -t vn-food .
#   docker run -p 8501:8501 -p 8000:8000 vn-food      # UI: http://localhost:8501, API: http://localhost:8000/docs
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MODEL_SOURCE=hub HF_REPO_ID=M1nhDuke/vn-food-classifier \
    API_URL=http://127.0.0.1:8000 \
    OMP_NUM_THREADS=1

COPY requirements-api.txt requirements-ui.txt ./
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-api.txt -r requirements-ui.txt

COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY scripts/start.sh scripts/start.sh

EXPOSE 8501 8000
CMD ["bash", "scripts/start.sh"]
