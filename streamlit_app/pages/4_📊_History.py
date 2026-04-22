"""
Page 4 — Analysis History
View past analyses stored in session state.
"""

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

css_path = Path(__file__).parent.parent / "assets" / "style.css"
if css_path.exists():
    with open(css_path, encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)



# ── Header ──────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align: center; padding: 1.5rem 0;">
    <h1 style="
        font-size: 2.2rem; font-weight: 800;
        background: linear-gradient(135deg, #60A5FA, #34D399);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    ">📊 Analysis History</h1>
    <p style="color: #94A3B8; max-width: 600px; margin: 0 auto;">
        View all past detection analyses from this session.
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── History Data ────────────────────────────────────────────────────
history = st.session_state.get("analysis_history", [])

if not history:
    st.markdown("""
    <div style="
        text-align: center; padding: 4rem 2rem;
        border: 2px dashed rgba(52, 211, 153, 0.3);
        border-radius: 16px; background: rgba(52, 211, 153, 0.03);
        margin: 2rem 0;
    ">
        <div style="font-size: 3rem; margin-bottom: 1rem;">📋</div>
        <h3 style="color: #E2E8F0;">No Analyses Yet</h3>
        <p style="color: #94A3B8;">
            Upload an image, video, or use the webcam to start detecting deepfakes.
            Your results will appear here.
        </p>
    </div>
    """, unsafe_allow_html=True)
else:
    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        verdict_filter = st.selectbox(
            "Filter by Verdict",
            ["All", "REAL", "FAKE", "INCONCLUSIVE"],
        )
    with col2:
        type_filter = st.selectbox(
            "Filter by Type",
            ["All", "image", "video", "webcam"],
        )
    with col3:
        sort_order = st.selectbox("Sort", ["Newest First", "Oldest First"])

    st.divider()

    # Apply filters
    filtered = history.copy()
    if verdict_filter != "All":
        filtered = [h for h in filtered if h.get("verdict") == verdict_filter]
    if type_filter != "All":
        filtered = [h for h in filtered if h.get("type") == type_filter]

    if sort_order == "Oldest First":
        filtered = list(reversed(filtered))

    # Stats
    total = len(history)
    real_count = sum(1 for h in history if h.get("verdict") == "REAL")
    fake_count = sum(1 for h in history if h.get("verdict") == "FAKE")
    inc_count = sum(1 for h in history if h.get("verdict") == "INCONCLUSIVE")

    cols = st.columns(4)
    with cols[0]:
        st.metric("Total Analyses", total)
    with cols[1]:
        st.metric("🟢 REAL", real_count)
    with cols[2]:
        st.metric("🔴 FAKE", fake_count)
    with cols[3]:
        st.metric("🟡 INCONCLUSIVE", inc_count)

    st.divider()

    # Display history
    for i, entry in enumerate(filtered):
        verdict = entry.get("verdict", "N/A")
        score = entry.get("score", 0)
        confidence = entry.get("confidence", 0)
        filename = entry.get("filename", "Unknown")
        latency = entry.get("latency_ms", 0)
        entry_type = entry.get("type", "image")

        if verdict == "REAL":
            badge_color = "#16A34A"
            badge_bg = "rgba(22, 163, 74, 0.15)"
        elif verdict == "FAKE":
            badge_color = "#DC2626"
            badge_bg = "rgba(220, 38, 38, 0.15)"
        else:
            badge_color = "#D97706"
            badge_bg = "rgba(217, 119, 6, 0.15)"

        st.markdown(f"""
        <div class="result-card" style="
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
        ">
            <div>
                <span style="color: #94A3B8; font-size: 0.8rem;">#{len(filtered)-i}</span>
                <strong style="color: #E2E8F0; margin-left: 0.5rem;">{filename}</strong>
                <span style="
                    background: rgba(59, 130, 246, 0.15);
                    color: #60A5FA;
                    padding: 0.2rem 0.5rem;
                    border-radius: 6px;
                    font-size: 0.75rem;
                    margin-left: 0.5rem;
                ">{entry_type.upper()}</span>
            </div>
            <div style="display: flex; align-items: center; gap: 1.5rem;">
                <span style="color: #94A3B8;">Score: <strong style="color: #E2E8F0;">{score:.4f}</strong></span>
                <span style="color: #94A3B8;">Confidence: <strong style="color: #E2E8F0;">{confidence*100:.1f}%</strong></span>
                <span style="color: #94A3B8;">⚡ {latency}ms</span>
                <span style="
                    background: {badge_bg};
                    color: {badge_color};
                    padding: 0.3rem 0.8rem;
                    border-radius: 8px;
                    font-weight: 700;
                    border: 1px solid {badge_color}40;
                ">{verdict}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Clear history
    if st.button("🗑️ Clear History", type="secondary"):
        st.session_state.analysis_history = []
        st.rerun()
