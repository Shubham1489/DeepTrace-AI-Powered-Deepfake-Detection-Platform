"""
Page 2 — Video Analysis
Upload a video for frame-by-frame deepfake detection with
per-second timeline, suspicious frame heatmaps, and downloadable report.
"""

import os
import sys
import time
import tempfile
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


# ── Load Model (with trained weights) ──────────────────────────────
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
        except Exception as e:
            st.error(f"Model loading failed: {e}")
            return None


engine = load_engine()

# ── Header ──────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align: center; padding: 1.5rem 0;">
    <h1 style="
        font-size: 2.2rem; font-weight: 800;
        background: linear-gradient(135deg, #60A5FA, #818CF8);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    ">Video Analysis</h1>
    <p style="color: #94A3B8; max-width: 600px; margin: 0 auto;">
        Upload a video for frame-by-frame deepfake analysis with
        confidence timeline, suspicious frame heatmaps, and CSV export.
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

uploaded_video = st.file_uploader(
    "Upload video file",
    type=["mp4", "avi", "mov", "mkv", "webm"],
    help="Accepted: MP4, AVI, MOV, MKV, WebM. Max 500MB.",
    key="video_uploader",
)

if uploaded_video is not None:
    file_size_mb = uploaded_video.size / (1024 * 1024)
    if file_size_mb > 500:
        st.error(f"File too large ({file_size_mb:.1f}MB). Max: 500MB.")
        st.stop()

    st.video(uploaded_video)
    st.markdown(f"**File:** {uploaded_video.name} | **Size:** {file_size_mb:.1f} MB")
    st.divider()

    # ── Analysis Controls ───────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    with col1:
        sample_rate = st.slider(
            "Frame sampling rate (fps)", 1, 5, 1,
            help="Frames analysed per second of video"
        )
    with col2:
        max_frames = st.slider(
            "Max frames to analyse", 10, 300, 60,
            help="Limit frames for faster processing"
        )
    with col3:
        generate_heatmaps = st.checkbox(
            "Generate heatmaps for suspicious frames",
            value=True,
            help="Grad-CAM heatmaps for the top suspicious frames"
        )

    analyse_col1, analyse_col2, analyse_col3 = st.columns([1, 2, 1])
    with analyse_col2:
        analyse_clicked = st.button(
            "Analyse Video", use_container_width=True, type="primary"
        )

    if analyse_clicked and engine:
        try:
            import cv2
        except ImportError:
            st.error("OpenCV required. Install: `pip install opencv-python-headless`")
            st.stop()

        # ── Extract & Analyse Frames ────────────────────────────────
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(uploaded_video.read())
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        duration = total_frames / fps

        st.markdown(
            f"**Duration:** {duration:.1f}s | **Total frames:** {total_frames:,} | "
            f"**FPS:** {fps:.0f} | **Sampling:** {sample_rate} fps"
        )

        frame_interval = max(1, int(fps / sample_rate))
        scores_timeline = []
        suspicious_frames = []  # Store top suspicious frames for heatmap
        progress_bar = st.progress(0, text="Analysing frames...")
        status_text = st.empty()
        frame_count = 0
        analysed = 0
        start_time = time.time()

        while cap.isOpened() and analysed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Lightweight analysis (no heatmap per frame)
                result = engine.analyse_video_frame(frame_rgb)

                entry = {
                    "timestamp": round(frame_count / fps, 1),
                    "frame": frame_count,
                    "score": result["score"],
                    "verdict": result["verdict"],
                    "confidence": result["confidence"],
                    "face_detected": result["face_detected"],
                }
                scores_timeline.append(entry)

                # Keep top suspicious frames for heatmap generation
                if result["score"] > 0.4:
                    suspicious_frames.append({
                        "frame_rgb": frame_rgb.copy(),
                        "frame_num": frame_count,
                        "timestamp": entry["timestamp"],
                        "score": result["score"],
                        "verdict": result["verdict"],
                    })

                analysed += 1
                elapsed = time.time() - start_time
                fps_analysis = analysed / elapsed if elapsed > 0 else 0
                progress_bar.progress(
                    min(analysed / max_frames, 1.0),
                    text=f"Analysed {analysed}/{max_frames} frames ({fps_analysis:.1f} fps)..."
                )
                status_text.caption(
                    f"Frame {frame_count} | Time: {entry['timestamp']}s | "
                    f"Score: {result['score']:.4f} | {result['verdict']}"
                )

            frame_count += 1

        cap.release()
        progress_bar.empty()
        status_text.empty()
        total_analysis_time = time.time() - start_time

        if not scores_timeline:
            st.warning("No frames could be analysed. Check the video file.")
            os.unlink(tmp_path)
            st.stop()

        # ── Overall Verdict ─────────────────────────────────────────
        all_scores = [s["score"] for s in scores_timeline]
        avg_score = np.mean(all_scores)
        max_score = np.max(all_scores)
        fake_count = sum(1 for s in scores_timeline if s["verdict"] == "FAKE")
        total_analysed = len(scores_timeline)
        fake_pct = fake_count / total_analysed

        if fake_pct > 0.3:
            overall_verdict = "FAKE"
        elif fake_pct > 0.1 or avg_score > 0.45:
            overall_verdict = "INCONCLUSIVE"
        else:
            overall_verdict = "REAL"

        overall_confidence = abs(avg_score - 0.5) * 2

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Verdict Badge ───────────────────────────────────────────
        from streamlit_app.components.verdict_badge import (
            render_verdict_badge, render_confidence_gauge,
        )
        render_verdict_badge(overall_verdict, avg_score, overall_confidence)
        st.markdown("<br>", unsafe_allow_html=True)
        render_confidence_gauge(avg_score)
        st.markdown("<br>", unsafe_allow_html=True)

        # ── Summary Metrics ─────────────────────────────────────────
        m1, m2, m3, m4, m5 = st.columns(5)
        metrics = [
            (m1, f"{total_analysed}", "Frames Analysed"),
            (m2, f"{fake_count}", "Suspicious Frames"),
            (m3, f"{avg_score:.4f}", "Average Score"),
            (m4, f"{max_score:.4f}", "Peak Score"),
            (m5, f"{total_analysis_time:.1f}s", "Analysis Time"),
        ]
        for col, (val, label) in metrics:
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{val}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """, unsafe_allow_html=True)

        st.divider()

        # ── Timeline Chart ──────────────────────────────────────────
        st.markdown("### Detection Timeline")

        from streamlit_app.components.heatmap_viewer import render_video_timeline
        render_video_timeline(scores_timeline, sample_rate)

        # ── Score Distribution per segment ──────────────────────────
        st.markdown("### Score Breakdown")
        score_bins = {"REAL (< 0.45)": 0, "INCONCLUSIVE (0.45-0.55)": 0, "FAKE (> 0.55)": 0}
        for s in scores_timeline:
            if s["score"] < 0.45:
                score_bins["REAL (< 0.45)"] += 1
            elif s["score"] > 0.55:
                score_bins["FAKE (> 0.55)"] += 1
            else:
                score_bins["INCONCLUSIVE (0.45-0.55)"] += 1

        bin_cols = st.columns(3)
        colors = ["#16A34A", "#D97706", "#DC2626"]
        for i, (col, (label, count)) in enumerate(zip(bin_cols, score_bins.items())):
            pct = count / total_analysed * 100
            with col:
                st.markdown(f"""
                <div class="metric-card" style="border-top: 3px solid {colors[i]};">
                    <div class="metric-value" style="color: {colors[i]};">{count} ({pct:.0f}%)</div>
                    <div class="metric-label">{label}</div>
                </div>
                """, unsafe_allow_html=True)

        st.divider()

        # ── Suspicious Frame Heatmaps ───────────────────────────────
        if generate_heatmaps and suspicious_frames:
            st.markdown("### Suspicious Frame Analysis")
            st.caption(
                f"Showing Grad-CAM heatmaps for the top suspicious frames "
                f"(score > 0.4). Found {len(suspicious_frames)} suspicious frames."
            )

            # Sort by score descending, take top 6
            suspicious_frames.sort(key=lambda x: x["score"], reverse=True)
            top_frames = suspicious_frames[:6]

            for idx, sf in enumerate(top_frames):
                with st.expander(
                    f"Frame {sf['frame_num']} | {sf['timestamp']}s | "
                    f"Score: {sf['score']:.4f} | {sf['verdict']}",
                    expanded=(idx < 2),
                ):
                    with st.spinner(f"Generating heatmap for frame {sf['frame_num']}..."):
                        heatmap_result = engine.analyse_image(
                            sf["frame_rgb"],
                            generate_heatmap=True,
                            generate_fft_map=True,
                        )

                    hm_cols = st.columns(3)
                    with hm_cols[0]:
                        st.image(
                            sf["frame_rgb"],
                            caption=f"Original (t={sf['timestamp']}s)",
                            use_container_width=True,
                        )
                    with hm_cols[1]:
                        if heatmap_result.get("heatmap") is not None:
                            st.image(
                                heatmap_result["heatmap"],
                                caption="Grad-CAM Heatmap",
                                use_container_width=True,
                            )
                        else:
                            st.info("Heatmap not available")
                    with hm_cols[2]:
                        if heatmap_result.get("fft_anomaly") is not None:
                            st.image(
                                heatmap_result["fft_anomaly"],
                                caption="FFT Anomaly Map",
                                use_container_width=True,
                            )
                        else:
                            st.info("FFT map not available")

                    detail_cols = st.columns(4)
                    detail_cols[0].metric("Score", f"{heatmap_result['score']:.4f}")
                    detail_cols[1].metric("Confidence", f"{heatmap_result['confidence']:.4f}")
                    detail_cols[2].metric("Verdict", heatmap_result["verdict"])
                    detail_cols[3].metric("Face Found", "Yes" if heatmap_result["face_detected"] else "No")

            st.divider()

        # ── Detailed Frame Table ────────────────────────────────────
        with st.expander("Frame-by-Frame Results", expanded=False):
            import pandas as pd
            df = pd.DataFrame(scores_timeline)
            st.dataframe(
                df, use_container_width=True,
                column_config={
                    "score": st.column_config.ProgressColumn(
                        "Score", min_value=0, max_value=1, format="%.4f"
                    ),
                    "timestamp": st.column_config.NumberColumn("Time (s)", format="%.1f"),
                },
            )

            csv = df.to_csv(index=False)
            st.download_button(
                "Download CSV Report",
                csv,
                f"deeptrace_video_{uploaded_video.name}.csv",
                "text/csv",
            )

        # ── Technical Details ───────────────────────────────────────
        with st.expander("Technical Details", expanded=False):
            st.json({
                "analysis_type": "video",
                "model": "DualStreamNet v1.1",
                "file": uploaded_video.name,
                "duration_sec": round(duration, 1),
                "total_frames": total_frames,
                "frames_analysed": total_analysed,
                "sample_rate_fps": sample_rate,
                "overall_verdict": overall_verdict,
                "avg_score": round(avg_score, 4),
                "max_score": round(max_score, 4),
                "fake_frame_pct": round(fake_pct * 100, 1),
                "suspicious_frames": len(suspicious_frames),
                "analysis_time_sec": round(total_analysis_time, 1),
            })

        # Save to history
        if "analysis_history" not in st.session_state:
            st.session_state.analysis_history = []
        st.session_state.analysis_history.append({
            "filename": uploaded_video.name,
            "verdict": overall_verdict,
            "score": round(avg_score, 4),
            "confidence": round(overall_confidence, 4),
            "latency_ms": int(total_analysis_time * 1000),
            "type": "video",
            "frames": total_analysed,
            "suspicious": fake_count,
        })

        # Cleanup temp file
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

else:
    st.markdown("""
    <div style="
        text-align: center; padding: 4rem 2rem;
        border: 2px dashed rgba(129, 140, 248, 0.3);
        border-radius: 16px; background: rgba(129, 140, 248, 0.03);
        margin: 2rem 0;
    ">
        <div style="font-size: 3rem; margin-bottom: 1rem;">🎬</div>
        <h3 style="color: #E2E8F0;">Upload a Video to Analyse</h3>
        <p style="color: #94A3B8;">
            Supports MP4, AVI, MOV, MKV, WebM — up to 500MB.<br>
            Frames are extracted and analysed individually with
            Grad-CAM heatmaps on suspicious segments.
        </p>
    </div>
    """, unsafe_allow_html=True)
