"""
Heatmap Viewer — Grad-CAM and FFT visualization component.
"""

import numpy as np
import streamlit as st
from PIL import Image


def render_heatmap_viewer(
    original_image: np.ndarray | Image.Image,
    heatmap: np.ndarray | None,
    fft_map: np.ndarray | None,
    fft_anomaly: np.ndarray | None,
):
    """
    Render forensic evidence panels: spatial heatmap and FFT analysis.

    Parameters
    ----------
    original_image : Original RGB image
    heatmap : Grad-CAM overlay image (RGB)
    fft_map : FFT magnitude map (grayscale)
    fft_anomaly : FFT anomaly highlighted image (RGB)
    """
    st.markdown("### 🔬 Forensic Evidence")

    tab1, tab2, tab3 = st.tabs([
        "📊 Spatial Analysis (Grad-CAM)",
        "📈 Frequency Analysis (FFT)",
        "🔍 Original Image"
    ])

    with tab1:
        if heatmap is not None:
            st.markdown("""
            <div class="result-card">
                <p style="color: #94A3B8; font-size: 0.85rem;">
                    Grad-CAM highlights which image regions most influenced the
                    model's decision. <strong>Red regions</strong> indicate areas
                    where deepfake artifacts were detected.
                </p>
            </div>
            """, unsafe_allow_html=True)
            st.image(
                heatmap,
                caption="Grad-CAM Heatmap Overlay — Red = High Attention",
                use_container_width=True,
            )
        else:
            st.info("Heatmap generation not available for this analysis.")

    with tab2:
        if fft_anomaly is not None or fft_map is not None:
            st.markdown("""
            <div class="result-card">
                <p style="color: #94A3B8; font-size: 0.85rem;">
                    The FFT (Fast Fourier Transform) reveals frequency-domain fingerprints.
                    AI-generated images often show periodic patterns in the frequency
                    spectrum. <strong>Red regions</strong> highlight anomalous frequencies.
                </p>
            </div>
            """, unsafe_allow_html=True)

            cols = st.columns(2)
            with cols[0]:
                if fft_map is not None:
                    st.image(
                        fft_map,
                        caption="FFT Magnitude Spectrum",
                        use_container_width=True,
                    )
            with cols[1]:
                if fft_anomaly is not None:
                    st.image(
                        fft_anomaly,
                        caption="Anomaly Detection (σ > 2.5)",
                        use_container_width=True,
                    )
        else:
            st.info("FFT analysis not available for this analysis.")

    with tab3:
        if original_image is not None:
            if isinstance(original_image, np.ndarray):
                st.image(original_image, caption="Original Input Image", use_container_width=True)
            else:
                st.image(original_image, caption="Original Input Image", use_container_width=True)


def render_video_timeline(scores: list[dict], fps: float = 1.0):
    """
    Render a video analysis timeline chart.

    Parameters
    ----------
    scores : list of dicts with keys: timestamp, score, verdict
    fps : frames per second analyzed
    """
    import plotly.graph_objects as go

    timestamps = [s["timestamp"] for s in scores]
    score_vals = [s["score"] for s in scores]

    fig = go.Figure()

    # Score line
    fig.add_trace(go.Scatter(
        x=timestamps,
        y=score_vals,
        mode='lines+markers',
        name='Fake Score',
        line=dict(color='#3B82F6', width=2),
        marker=dict(size=4),
        fill='tonexty',
        fillcolor='rgba(59, 130, 246, 0.1)',
    ))

    # Threshold line
    fig.add_hline(y=0.5, line_dash="dash", line_color="#EF4444",
                  annotation_text="FAKE Threshold")

    # Inconclusive zone
    fig.add_hrect(y0=0.45, y1=0.55, fillcolor="rgba(245, 158, 11, 0.1)",
                  line_width=0)

    fig.update_layout(
        title="Deepfake Confidence Timeline",
        xaxis_title="Time (seconds)",
        yaxis_title="Fake Probability",
        yaxis=dict(range=[0, 1]),
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(17, 24, 39, 0.5)',
        height=400,
        font=dict(family="Inter", color="#E2E8F0"),
    )

    st.plotly_chart(fig, use_container_width=True)
