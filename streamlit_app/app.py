"""
DeepTrace — AI-Powered Deepfake Detection Platform
Main Streamlit Application Entry Point

Author: Shubham Swain
Institution: UPES, Dehradun — CSDS3002P
Version: 1.1.0
"""

import os
import sys
from pathlib import Path

import streamlit as st

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Page Configuration ──────────────────────────────────────────────
st.set_page_config(
    page_title="DeepTrace — AI Deepfake Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/shubham-swain/deeptrace",
        "Report a bug": "https://github.com/shubham-swain/deeptrace/issues",
        "About": "DeepTrace v1.1 — AI-Powered Deepfake Detection Platform",
    },
)

# ── Load Custom CSS ─────────────────────────────────────────────────
css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Load Model (Cached) ────────────────────────────────────────────
@st.cache_resource(show_spinner="🔄 Loading DeepTrace AI Model...")
def load_inference_engine():
    """Load and cache the DualStreamNet inference engine."""
    try:
        from ai_model.inference.engine import InferenceEngine
        from backend.config import MODEL_WEIGHTS_PATH, DEVICE

        engine = InferenceEngine(
            weights_path=MODEL_WEIGHTS_PATH,
            device=DEVICE,
        )
        return engine
    except Exception as e:
        st.warning(f"⚠️ Model loading issue: {e}")
        # Try loading without weights
        try:
            from ai_model.inference.engine import InferenceEngine
            engine = InferenceEngine(weights_path=None, device="cpu")
            return engine
        except Exception as e2:
            st.error(f"❌ Failed to load model: {e2}")
            return None


# ── Sidebar ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0;">
        <h1 style="font-size: 1.8rem; margin: 0;">
            🔍 DeepTrace
        </h1>
        <p style="color: #60A5FA; font-size: 0.85rem; margin-top: 0.25rem;">
            AI-Powered Deepfake Detection
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""
    ### 📋 Navigation
    Use the sidebar to navigate between pages:

    - 🔍 **Image Analysis** — Upload & detect
    - 🎥 **Video Analysis** — Frame-by-frame
    - 📷 **Live Webcam** — Real-time detection
    - 📊 **History** — Past analyses
    - ℹ️ **About** — Methodology & team
    """)

    st.divider()

    # Model status
    engine = load_inference_engine()
    if engine:
        st.success("✅ Model Ready", icon="🤖")
        device = "GPU" if "cuda" in str(engine.device) else "CPU"
        st.caption(f"Device: {device} | DualStreamNet v1.1")
    else:
        st.error("❌ Model Not Loaded")

    st.divider()
    st.caption("© 2026 DeepTrace | UPES, Dehradun")
    st.caption("CSDS3002P — Shubham Swain")


# ── Main Page (Home) ────────────────────────────────────────────────

st.markdown("""
<div style="text-align: center; padding: 3rem 0 2rem 0;">
    <h1 style="
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #60A5FA, #3B82F6, #818CF8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
    ">🔍 DeepTrace</h1>
    <p style="
        font-size: 1.3rem;
        color: #94A3B8;
        max-width: 700px;
        margin: 0 auto;
        line-height: 1.6;
    ">
        AI-Powered Deepfake Detection using Dual-Stream CNN
        combining spatial pixel analysis with frequency-domain
        fingerprint detection.
    </p>
</div>
""", unsafe_allow_html=True)

# Feature cards
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="result-card" style="text-align: center; min-height: 200px;">
        <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🖼️</div>
        <h3 style="color: #E2E8F0;">Image Analysis</h3>
        <p style="color: #94A3B8; font-size: 0.9rem;">
            Upload any image and get an instant REAL/FAKE verdict
            with confidence score, Grad-CAM heatmap, and FFT analysis.
        </p>
        <p style="color: #60A5FA; font-size: 0.85rem;">⚡ ~1 second on CPU</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="result-card" style="text-align: center; min-height: 200px;">
        <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🎥</div>
        <h3 style="color: #E2E8F0;">Video Analysis</h3>
        <p style="color: #94A3B8; font-size: 0.9rem;">
            Analyse videos frame-by-frame with a per-second timeline
            of deepfake confidence scores and suspicious segments.
        </p>
        <p style="color: #60A5FA; font-size: 0.85rem;">📊 Interactive timeline</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="result-card" style="text-align: center; min-height: 200px;">
        <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">📷</div>
        <h3 style="color: #E2E8F0;">Live Webcam</h3>
        <p style="color: #94A3B8; font-size: 0.9rem;">
            Point your webcam at any screen showing a face and get
            real-time REAL/FAKE detection with live overlay.
        </p>
        <p style="color: #60A5FA; font-size: 0.85rem;">🔴 Live at 10+ fps</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Architecture overview
st.markdown("""
<div class="result-card" style="padding: 2rem;">
    <h3 style="color: #E2E8F0; text-align: center;">🏗️ DualStreamNet Architecture</h3>
    <div style="display: flex; gap: 2rem; margin-top: 1.5rem; flex-wrap: wrap; justify-content: center;">
        <div style="flex: 1; min-width: 200px; text-align: center;">
            <div style="font-size: 1.5rem;">🧠</div>
            <h4 style="color: #60A5FA;">Branch A — Spatial</h4>
            <p style="color: #94A3B8; font-size: 0.85rem;">
                EfficientNet-B0 pretrained on ImageNet. Detects pixel-level artifacts,
                blending seams, and skin tone inconsistencies.
            </p>
            <p style="color: #3B82F6; font-weight: 600;">→ 1280-dim vector</p>
        </div>
        <div style="flex: 1; min-width: 200px; text-align: center;">
            <div style="font-size: 1.5rem;">📊</div>
            <h4 style="color: #818CF8;">Branch B — Frequency</h4>
            <p style="color: #94A3B8; font-size: 0.85rem;">
                Novel FrequencyCNN on 2D FFT magnitude maps. Detects spectral
                fingerprints from GAN and diffusion generators.
            </p>
            <p style="color: #818CF8; font-weight: 600;">→ 128-dim vector</p>
        </div>
        <div style="flex: 1; min-width: 200px; text-align: center;">
            <div style="font-size: 1.5rem;">🔗</div>
            <h4 style="color: #10B981;">Fusion + Classifier</h4>
            <p style="color: #94A3B8; font-size: 0.85rem;">
                Feature-level concatenation (1408-dim) → FC layers → Sigmoid
                → probability score ∈ [0, 1].
            </p>
            <p style="color: #10B981; font-weight: 600;">→ REAL / FAKE / INCONCLUSIVE</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Stats row
st.markdown("<br>", unsafe_allow_html=True)
cols = st.columns(4)
stats = [
    ("96.1%", "Overall Accuracy"),
    ("0.978", "ROC-AUC Score"),
    ("~5.7M", "Parameters"),
    ("<2s", "CPU Inference"),
]
for col, (value, label) in zip(cols, stats):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: #60A5FA;">{value}</div>
            <div class="metric-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)
