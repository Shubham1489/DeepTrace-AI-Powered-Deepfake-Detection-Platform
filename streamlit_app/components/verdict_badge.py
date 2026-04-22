"""
Verdict Badge — Reusable component for displaying detection verdicts.
"""

import streamlit as st


def render_verdict_badge(verdict: str, score: float, confidence: float):
    """
    Render a large, colour-coded verdict badge.

    Parameters
    ----------
    verdict : str — REAL | FAKE | INCONCLUSIVE
    score : float — raw sigmoid score [0, 1]
    confidence : float — confidence [0, 1]
    """
    if verdict == "FAKE":
        css_class = "verdict-fake"
        icon = "🔴"
        description = "AI-Generated Content Detected"
    elif verdict == "REAL":
        css_class = "verdict-real"
        icon = "🟢"
        description = "Authentic Content"
    else:
        css_class = "verdict-inconclusive"
        icon = "🟡"
        description = "Insufficient Evidence"

    st.markdown(f"""
    <div class="{css_class}" style="margin: 1rem 0;">
        <div style="font-size: 1rem; opacity: 0.8; margin-bottom: 0.25rem;">DETECTION RESULT</div>
        <div style="font-size: 2.5rem; font-weight: 800;">{icon} {verdict}</div>
        <div style="font-size: 0.9rem; opacity: 0.7; margin-top: 0.25rem;">{description}</div>
    </div>
    """, unsafe_allow_html=True)


def render_metrics_row(score: float, confidence: float, latency_ms: int, face_detected: bool):
    """Render a row of metric cards below the verdict."""
    cols = st.columns(4)

    with cols[0]:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{score:.4f}</div>
            <div class="metric-label">Raw Score</div>
        </div>
        """, unsafe_allow_html=True)

    with cols[1]:
        conf_pct = confidence * 100
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{conf_pct:.1f}%</div>
            <div class="metric-label">Confidence</div>
        </div>
        """, unsafe_allow_html=True)

    with cols[2]:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{latency_ms}ms</div>
            <div class="metric-label">Latency</div>
        </div>
        """, unsafe_allow_html=True)

    with cols[3]:
        face_icon = "✅" if face_detected else "⚠️"
        face_text = "Yes" if face_detected else "No"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{face_icon} {face_text}</div>
            <div class="metric-label">Face Detected</div>
        </div>
        """, unsafe_allow_html=True)


def render_confidence_gauge(score: float):
    """Render a visual confidence gauge using Streamlit progress bar."""
    col1, col2, col3 = st.columns([1, 3, 1])
    with col1:
        st.markdown("**REAL**")
    with col2:
        # Map score to color
        if score < 0.45:
            color = "#16A34A"
        elif score > 0.55:
            color = "#DC2626"
        else:
            color = "#D97706"

        st.markdown(f"""
        <div style="
            background: rgba(30, 41, 59, 0.6);
            border-radius: 10px;
            height: 24px;
            position: relative;
            overflow: hidden;
        ">
            <div style="
                width: {score * 100}%;
                height: 100%;
                background: linear-gradient(90deg, #16A34A, #D97706 45%, #DC2626);
                border-radius: 10px;
                transition: width 1s ease;
            "></div>
            <div style="
                position: absolute;
                left: {score * 100}%;
                top: -4px;
                width: 4px;
                height: 32px;
                background: white;
                border-radius: 2px;
                box-shadow: 0 0 8px rgba(255,255,255,0.5);
            "></div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("**FAKE**")
