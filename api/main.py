"""FastAPI service for Vietnamese food classification.

Run: uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
import io
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from api.schemas import ClassesResponse, ClassInfo, HealthResponse, PredictResponse
from src.inference import Predictor, display_name

load_dotenv()

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_BYTES = 10 * 1024 * 1024
# A small PNG can decode to gigabytes; cap pixels before decoding (dataset max is ~41 MP).
MAX_PIXELS = 50_000_000

state: dict[str, Predictor] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["predictor"] = Predictor()  # loaded once at startup
    yield
    state.clear()


app = FastAPI(title="vn-food-classifier API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def get_predictor() -> Predictor:
    if "predictor" not in state:
        raise HTTPException(503, "Model is not loaded")
    return state["predictor"]


@app.get("/")
def root() -> dict:
    return {
        "name": "vn-food-classifier",
        "description": "Vietnamese food recognition (30 dishes)",
        "endpoints": ["/health", "/classes", "/predict", "/docs"],
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    p = state.get("predictor")
    if p is None:
        return HealthResponse(status="unavailable", model_loaded=False)
    return HealthResponse(
        status="ok", model_loaded=True, device=str(p.device),
        model_name=p.model_name, num_classes=len(p.class_names),
    )


@app.get("/classes", response_model=ClassesResponse)
def classes() -> ClassesResponse:
    names = get_predictor().class_names
    return ClassesResponse(count=len(names), classes=[ClassInfo(label=n, display_name=display_name(n)) for n in names])


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...), top_k: int = Query(3, ge=1, le=30)) -> PredictResponse:
    predictor = get_predictor()
    ext = Path(file.filename or "").suffix.lower()
    if file.content_type not in ALLOWED_TYPES or ext not in ALLOWED_EXTS:
        raise HTTPException(400, f"Unsupported file type '{file.content_type}' ({ext or 'no extension'}). "
                                 "Allowed: jpg, jpeg, png, webp.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(400, f"File too large. Max size is {MAX_BYTES // (1024 * 1024)} MB.")
    too_big = f"Image resolution too large. Max is {MAX_PIXELS // 1_000_000} megapixels."
    try:
        image = Image.open(io.BytesIO(data))  # reads the header only
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(400, too_big)
        image.load()
    except Image.DecompressionBombError:
        raise HTTPException(400, too_big)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File is not a valid image or is corrupted.")

    start = time.perf_counter()
    result = predictor.predict(image, top_k=top_k)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return PredictResponse(**result, inference_time_ms=round(elapsed_ms, 2))
