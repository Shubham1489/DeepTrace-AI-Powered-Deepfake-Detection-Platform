"""
Page 1 — Image Analysis
Upload an image and receive deepfake detection results with
Grad-CAM heatmap and FFT frequency analysis.
"""

import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load CSS
css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ── Load Model (with trained weights) ──────────────────────────────
@st.cache_resource(show_spinner="Loading DeepTrace AI Model...")
def load_engine():
    try:
        from ai_model.inference.engine import InferenceEngine
        from backend.config import MODEL_WEIGHTS_PATH, DEVICE
        return InferenceEngine(weights_path=MODEL_WEIGHTS_PATH, device=DEVICE)
    except Exception as e:
        st.warning(f"Loading with config failed ({e}), trying defaults...")
        try:
            from ai_model.inference.engine import InferenceEngine
            weights = PROJECT_ROOT / "ai_model" / "weights" / "deeptrace_dualstream_v1.pth"
            wp = str(weights) if weights.exists() else None
            return InferenceEngine(weights_path=wp, device="cpu")
        except Exception as e2:
            st.error(f"Model loading failed: {e2}")
            return None


engine = load_engine()

# ── Page Header ─────────────────────────────────────────────────────
st.markdown("""
<div style="text-align: center; padding: 1.5rem 0;">
    <h1 style="
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #60A5FA, #3B82F6);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        background-clip: text;
    ">Image Analysis</h1>
    <p style="color: #94A3B8; max-width: 600px; margin: 0 auto;">
        Upload an image to detect deepfakes using our dual-stream CNN.
        Supports JPEG, PNG, WebP, BMP — up to 20MB.
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Upload Zone ─────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Drag and drop an image or click to browse",
    type=["jpg", "jpeg", "png", "webp", "bmp"],
    help="Accepted formats: JPEG, PNG, WebP, BMP. Max size: 20MB.",
    key="image_uploader",
)

if uploaded_file is not None:
    # Validate file size
    file_size_mb = uploaded_file.size / (1024 * 1024)
    if file_size_mb > 20:
        st.error(f"File too large ({file_size_mb:.1f}MB). Maximum allowed: 20MB.")
        st.stop()

    # Load image
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)

    # Show uploaded image
    col_img, col_info = st.columns([2, 1])
    with col_img:
        st.image(image, caption=f"{uploaded_file.name}", use_container_width=True)

    with col_info:
        st.markdown("""
        <div class="result-card">
            <h4 style="color: #E2E8F0;">File Details</h4>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(f"**Filename:** {uploaded_file.name}")
        st.markdown(f"**Size:** {file_size_mb:.2f} MB")
        st.markdown(f"**Dimensions:** {image.width} x {image.height}")
        st.markdown(f"**Format:** {uploaded_file.type}")

    st.divider()

    # ── Analyse Button ──────────────────────────────────────────────
    analyse_col1, analyse_col2, analyse_col3 = st.columns([1, 2, 1])
    with analyse_col2:
        analyse_clicked = st.button(
            "Analyse Image",
            use_container_width=True,
            type="primary",
            key="analyse_btn",
        )

    if analyse_clicked:
        if engine is None:
            st.error("AI Model not loaded. Please check the installation.")
            st.stop()

        # Run analysis
        with st.spinner("Running DualStreamNet inference..."):
            result = engine.analyse_image(
                image,
                generate_heatmap=True,
                generate_fft_map=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Verdict Badge ───────────────────────────────────────────
        from streamlit_app.components.verdict_badge import (
            render_verdict_badge,
            render_metrics_row,
            render_confidence_gauge,
        )

        render_verdict_badge(
            result["verdict"],
            result["score"],
            result["confidence"],
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Confidence Gauge ────────────────────────────────────────
        render_confidence_gauge(result["score"])

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Metrics ─────────────────────────────────────────────────
        render_metrics_row(
            result["score"],
            result["confidence"],
            result["latency_ms"],
            result["face_detected"],
        )

        st.divider()

        # ── Forensic Evidence ───────────────────────────────────────
        from streamlit_app.components.heatmap_viewer import render_heatmap_viewer

        render_heatmap_viewer(
            original_image=img_array,
            heatmap=result.get("heatmap"),
            fft_map=result.get("fft_map"),
            fft_anomaly=result.get("fft_anomaly"),
        )

        st.divider()

        # ── Technical Details Expander ──────────────────────────────
        with st.expander("Technical Details", expanded=False):
            st.json({
                "analysis_type": "single_image",
                "model": "DualStreamNet v1.1",
                "branches": {
                    "spatial": "EfficientNet-B0 (1280-dim)",
                    "frequency": "FrequencyCNN (128-dim)",
                    "fused": "1408-dim -> FC(512) -> FC(256) -> FC(1) -> Sigmoid",
                },
                "verdict": result["verdict"],
                "raw_score": result["score"],
                "confidence": result["confidence"],
                "face_detected": result["face_detected"],
                "face_bbox": result.get("face_bbox"),
                "latency_ms": result["latency_ms"],
                "thresholds": {
                    "real": "score < 0.45",
                    "inconclusive": "0.45 <= score <= 0.55",
                    "fake": "score > 0.55",
                },
            })

        # Save to session state for history
        if "analysis_history" not in st.session_state:
            st.session_state.analysis_history = []

        st.session_state.analysis_history.append({
            "filename": uploaded_file.name,
            "verdict": result["verdict"],
            "score": result["score"],
            "confidence": result["confidence"],
            "latency_ms": result["latency_ms"],
            "type": "image",
        })

else:
    # Empty state
    st.markdown("""
    <div style="
        text-align: center;
        padding: 4rem 2rem;
        border: 2px dashed rgba(59, 130, 246, 0.3);
        border-radius: 16px;
        background: rgba(59, 130, 246, 0.03);
        margin: 2rem 0;
    ">
        <div style="font-size: 3rem; margin-bottom: 1rem;">📤</div>
        <h3 style="color: #E2E8F0;">Upload an Image to Analyse</h3>
        <p style="color: #94A3B8;">
            Drag and drop or click the upload button above.<br>
            Supports JPEG, PNG, WebP, BMP — up to 20MB.
        </p>
    </div>
    """, unsafe_allow_html=True)
