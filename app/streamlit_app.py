"""Streamlit UI that calls the FastAPI backend.

Run: streamlit run app/streamlit_app.py
"""
import io
import os

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from PIL import Image

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
GITHUB_URL = "https://github.com/M1nhDuke/vn-food-classifier"
HF_URL = "https://huggingface.co/M1nhDuke/vn-food-classifier"
LOW_CONFIDENCE = 0.5

st.set_page_config(page_title="Vietnamese Food Classifier", page_icon="🍜", layout="wide")


@st.cache_data(ttl=30, show_spinner=False)
def api_get(path: str) -> dict | None:
    """GET a JSON endpoint; None if the API is unreachable."""
    try:
        r = requests.get(f"{API_URL}{path}", timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return None


def call_predict(data: bytes, filename: str, mime: str) -> tuple[dict | None, str | None]:
    """POST the image to /predict. Returns (result, error_message)."""
    try:
        r = requests.post(f"{API_URL}/predict", params={"top_k": 3},
                          files={"file": (filename, data, mime)}, timeout=90)  # a sleeping free Render API needs ~1 min to wake
    except requests.ConnectionError:
        return None, f"Cannot reach the API at {API_URL}. Make sure the FastAPI server is running."
    except requests.Timeout:
        return None, "The API took too long to respond. Please try again."
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        return None, f"API error ({r.status_code}): {detail}"
    return r.json(), None


# ---------------- Sidebar ----------------
health = api_get("/health")
with st.sidebar:
    st.title("🍜 VN Food Classifier")
    st.write("Recognizes **30 Vietnamese dishes** from a photo using a deep learning model "
             "(transfer learning with `timm`) served through FastAPI.")

    st.subheader("Model info")
    if health and health.get("model_loaded"):
        st.success("API is online")
        st.markdown(f"- **Model:** `{health['model_name']}`\n"
                    f"- **Device:** `{health['device']}`\n"
                    f"- **Classes:** {health['num_classes']}")
    else:
        st.error(f"API is unreachable\n\n`{API_URL}`")

    classes = api_get("/classes")
    if classes:
        with st.expander(f"Supported dishes ({classes['count']})"):
            st.write("\n".join(f"- {c['display_name']}" for c in classes["classes"]))

    st.subheader("Links")
    st.markdown(f"- [GitHub]({GITHUB_URL})\n- [Hugging Face]({HF_URL})")

# ---------------- Main ----------------
st.title("Vietnamese Food Recognition")
st.caption("Upload or take a photo of a dish to get its name and a confidence score.")

tab_upload, tab_camera = st.tabs(["📁 Upload image", "📷 Take photo"])
with tab_upload:
    uploaded = st.file_uploader("Choose an image (jpg, jpeg, png, webp, max 10 MB)",
                                type=["jpg", "jpeg", "png", "webp"])
with tab_camera:
    captured = st.camera_input("Take a photo of the dish")

image_file = uploaded or captured
if image_file is None:
    st.info("👆 Upload or take a photo to get started.")
    st.stop()

data = image_file.getvalue()
col_img, col_res = st.columns([1, 1], gap="large")
with col_img:
    st.image(Image.open(io.BytesIO(data)), caption="Input image", use_container_width=True)

with col_res:
    with st.spinner("Recognizing..."):
        result, error = call_predict(data, image_file.name or "camera.jpg", image_file.type or "image/jpeg")
    if error:
        st.error(error)
        st.stop()

    st.markdown("#### Result")
    st.markdown(f"<h1 style='margin:0'>{result['display_name']}</h1>", unsafe_allow_html=True)
    st.metric("Confidence", f"{result['confidence']:.1%}")
    st.progress(result["confidence"])
    if result["confidence"] < LOW_CONFIDENCE:
        st.warning("⚠️ Low confidence (< 50%). The photo may be unclear, or the dish may not be one of the 30 supported dishes.")

    st.markdown("#### Top 3 predictions")
    df = pd.DataFrame(result["top_k"]).set_index("display_name")[["confidence"]]
    # In horizontal mode x_label names the category axis, y_label the value axis.
    st.bar_chart(df, horizontal=True, sort="-confidence", x_label="", y_label="Confidence")
    st.caption(f"Inference time: {result['inference_time_ms']:.1f} ms")
