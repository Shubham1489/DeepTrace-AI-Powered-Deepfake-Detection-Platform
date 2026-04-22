"""
Page 3 — Live Webcam Detection
Real-time deepfake detection using webcam feed.
"""

import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)



@st.cache_resource(show_spinner="Loading DeepTrace AI Model...")
def load_engine():
    try:
        from ai_model.inference.engine import InferenceEngine
        from backend.config import MODEL_WEIGHTS_PATH, DEVICE
        return InferenceEngine(weights_path=MODEL_WEIGHTS_PATH, device=DEVICE)
    except Exception:
        try:
            from ai_model.inference.engine import InferenceEngine
            weights = PROJECT_ROOT / "ai_model" / "weights" / "deeptrace_dualstream_v1.pth"
            wp = str(weights) if weights.exists() else None
            return InferenceEngine(weights_path=wp, device="cpu")
        except Exception:
            return None

engine = load_engine()

# ── Header ──────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align: center; padding: 1.5rem 0;">
    <h1 style="
        font-size: 2.2rem; font-weight: 800;
        background: linear-gradient(135deg, #60A5FA, #F472B6);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    ">📷 Live Webcam Detection</h1>
    <p style="color: #94A3B8; max-width: 600px; margin: 0 auto;">
        Capture frames from your webcam for real-time deepfake analysis.
        Point the camera at a screen showing a face for best results.
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Webcam Capture ──────────────────────────────────────────────────
st.markdown("### 📸 Webcam Capture")

camera_input = st.camera_input(
    "Take a photo to analyse",
    help="Click the button to capture a frame from your webcam",
    key="webcam_capture",
)

if camera_input is not None:
    image = Image.open(camera_input).convert("RGB")
    img_array = np.array(image)

    if engine:
        with st.spinner("🔬 Analysing captured frame..."):
            result = engine.analyse_image(image, generate_heatmap=True, generate_fft_map=True)

        # Display results
        col1, col2 = st.columns([1, 1])

        with col1:
            st.image(image, caption="Captured Frame", use_container_width=True)

        with col2:
            from streamlit_app.components.verdict_badge import render_verdict_badge
            render_verdict_badge(result["verdict"], result["score"], result["confidence"])

            st.markdown(f"""
            <div class="metric-card" style="margin-top: 1rem;">
                <div class="metric-value">{result['score']:.4f}</div>
                <div class="metric-label">Fake Probability</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"**Confidence:** {result['confidence']*100:.1f}%")
            st.markdown(f"**Face Detected:** {'✅ Yes' if result['face_detected'] else '⚠️ No'}")
            st.markdown(f"**Latency:** {result['latency_ms']}ms")

        st.divider()

        # Show forensic evidence
        if result.get("heatmap") is not None or result.get("fft_anomaly") is not None:
            from streamlit_app.components.heatmap_viewer import render_heatmap_viewer
            render_heatmap_viewer(
                original_image=img_array,
                heatmap=result.get("heatmap"),
                fft_map=result.get("fft_map"),
                fft_anomaly=result.get("fft_anomaly"),
            )
    else:
        st.error("❌ AI Model not loaded.")

else:
    st.markdown("""
    <div style="
        text-align: center; padding: 3rem 2rem;
        border: 2px dashed rgba(244, 114, 182, 0.3);
        border-radius: 16px; background: rgba(244, 114, 182, 0.03);
        margin: 2rem 0;
    ">
        <div style="font-size: 3rem; margin-bottom: 1rem;">📷</div>
        <h3 style="color: #E2E8F0;">Click the Camera to Capture</h3>
        <p style="color: #94A3B8;">
            Allow camera access when prompted, then click the capture button.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="result-card" style="margin-top: 1rem;">
        <h4 style="color: #E2E8F0;">💡 Tips for Best Results</h4>
        <ul style="color: #94A3B8;">
            <li>Point your webcam <strong>at a screen</strong> showing a face for deepfake testing</li>
            <li>Ensure <strong>good lighting</strong> — avoid harsh shadows on the face</li>
            <li>The face should be <strong>clearly visible</strong> and at least 80px wide</li>
            <li>Results work best with <strong>frontal face views</strong></li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
