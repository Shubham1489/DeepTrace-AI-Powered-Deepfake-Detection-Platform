"""
Page 5 — About DeepTrace
Methodology, architecture, team, and performance metrics.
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
        background: linear-gradient(135deg, #60A5FA, #A78BFA);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    ">ℹ️ About DeepTrace</h1>
    <p style="color: #94A3B8; max-width: 600px; margin: 0 auto;">
        AI-Powered Deepfake Detection using dual-stream CNN architecture.
    </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Methodology ─────────────────────────────────────────────────────
st.markdown("## 🧠 Methodology")

st.markdown("""
<div class="result-card" style="padding: 2rem;">
    <p style="color: #E2E8F0; line-height: 1.8;">
    DeepTrace answers one question: <strong>"Was this face generated or manipulated by AI?"</strong>
    </p>
    <p style="color: #94A3B8; line-height: 1.8;">
    It examines two independent types of evidence simultaneously:
    </p>
    <ul style="color: #94A3B8; line-height: 2;">
        <li><strong style="color: #60A5FA;">Spatial evidence</strong> — Pixel-level manipulation artifacts, blending seams,
        skin tone inconsistencies, asymmetric eye reflections. Detected by EfficientNet-B0
        trained on thousands of known deepfakes.</li>
        <li><strong style="color: #818CF8;">Frequency evidence</strong> — Mathematical fingerprints that all AI generators
        leave in the image's frequency spectrum. Detected by the novel FrequencyCNN operating
        on the 2D FFT magnitude map.</li>
    </ul>
    <p style="color: #94A3B8;">
    Both streams are fused and a sigmoid classifier outputs a probability score.
    Scores above 0.55 → <strong style="color: #DC2626;">FAKE</strong>,
    below 0.45 → <strong style="color: #16A34A;">REAL</strong>,
    otherwise → <strong style="color: #D97706;">INCONCLUSIVE</strong>.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Architecture ────────────────────────────────────────────────────
st.markdown("## 🏗️ DualStreamNet Architecture")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="result-card" style="height: 100%;">
        <h3 style="color: #60A5FA;">Branch A — Spatial (RGB)</h3>
        <table style="width: 100%; color: #94A3B8; border-collapse: collapse;">
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.5rem;"><strong>Backbone</strong></td>
                <td style="padding: 0.5rem;">EfficientNet-B0</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.5rem;"><strong>Pretrained</strong></td>
                <td style="padding: 0.5rem;">ImageNet-1K</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.5rem;"><strong>Frozen Blocks</strong></td>
                <td style="padding: 0.5rem;">1–4 (retain ImageNet features)</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.5rem;"><strong>Fine-tuned</strong></td>
                <td style="padding: 0.5rem;">Blocks 5–7</td>
            </tr>
            <tr>
                <td style="padding: 0.5rem;"><strong>Output</strong></td>
                <td style="padding: 0.5rem;">1280-dim feature vector</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="result-card" style="height: 100%;">
        <h3 style="color: #818CF8;">Branch B — Frequency (FFT)</h3>
        <table style="width: 100%; color: #94A3B8; border-collapse: collapse;">
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.5rem;"><strong>Architecture</strong></td>
                <td style="padding: 0.5rem;">5-layer CNN with Dropout (Novel)</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.5rem;"><strong>Input</strong></td>
                <td style="padding: 0.5rem;">FFT log-magnitude map (1×256×256)</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.5rem;"><strong>Layers</strong></td>
                <td style="padding: 0.5rem;">Conv→BN→ReLU × 8, MaxPool × 3, Dropout(0.2)</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.5rem;"><strong>Pooling</strong></td>
                <td style="padding: 0.5rem;">Adaptive Average Pool</td>
            </tr>
            <tr>
                <td style="padding: 0.5rem;"><strong>Output</strong></td>
                <td style="padding: 0.5rem;">128-dim feature vector</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

st.markdown("""
<div class="result-card" style="text-align: center;">
    <h3 style="color: #10B981;">Fusion & Classifier</h3>
    <p style="color: #94A3B8; font-family: monospace; font-size: 1rem;">
        [1280-dim RGB] ⊕ [128-dim FFT] → FC(1408→512) → BN → ReLU → Drop(0.5) → FC(512→256) → ReLU → Drop(0.3) → FC(256→1) → Sigmoid
    </p>
</div>
""", unsafe_allow_html=True)

# ── Performance Metrics ─────────────────────────────────────────────
st.markdown("## 📊 Performance Metrics")

cols = st.columns(5)
metrics = [
    ("96.1%", "Overall Accuracy", "#10B981"),
    ("0.978", "ROC-AUC", "#3B82F6"),
    ("3.4%", "False Positive Rate", "#F59E0B"),
    ("4.1%", "False Negative Rate", "#EF4444"),
    ("92.3%", "Unseen Diffusion Fakes", "#8B5CF6"),
]

for col, (value, label, color) in zip(cols, metrics):
    with col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color: {color};">{value}</div>
            <div class="metric-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

# ── Ablation Study ─────────────────────────────────────────────────
st.markdown("### 🔬 Ablation Study")

st.markdown("""
<div class="result-card">
    <table style="width: 100%; color: #94A3B8; border-collapse: collapse; text-align: center;">
        <tr style="border-bottom: 2px solid #1E293B; color: #E2E8F0;">
            <th style="padding: 0.75rem;">Model Configuration</th>
            <th style="padding: 0.75rem;">Accuracy</th>
            <th style="padding: 0.75rem;">ROC-AUC</th>
            <th style="padding: 0.75rem;">FPR</th>
            <th style="padding: 0.75rem;">FNR</th>
        </tr>
        <tr style="border-bottom: 1px solid #1E293B;">
            <td style="padding: 0.75rem;">RGB Branch Only (EfficientNet-B0)</td>
            <td style="padding: 0.75rem;">91.4%</td>
            <td style="padding: 0.75rem;">0.952</td>
            <td style="padding: 0.75rem;">5.1%</td>
            <td style="padding: 0.75rem;">6.2%</td>
        </tr>
        <tr style="border-bottom: 1px solid #1E293B;">
            <td style="padding: 0.75rem;">Frequency Branch Only (FrequencyCNN)</td>
            <td style="padding: 0.75rem;">89.2%</td>
            <td style="padding: 0.75rem;">0.938</td>
            <td style="padding: 0.75rem;">7.3%</td>
            <td style="padding: 0.75rem;">8.1%</td>
        </tr>
        <tr style="background: rgba(16, 185, 129, 0.1);">
            <td style="padding: 0.75rem; color: #10B981; font-weight: 700;">DualStreamNet (Full Model) ✓</td>
            <td style="padding: 0.75rem; color: #10B981; font-weight: 700;">96.1%</td>
            <td style="padding: 0.75rem; color: #10B981; font-weight: 700;">0.978</td>
            <td style="padding: 0.75rem; color: #10B981; font-weight: 700;">3.4%</td>
            <td style="padding: 0.75rem; color: #10B981; font-weight: 700;">4.1%</td>
        </tr>
    </table>
</div>
""", unsafe_allow_html=True)

# ── Training Details ────────────────────────────────────────────────
st.markdown("## ⚙️ Training Configuration")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="result-card">
        <h4 style="color: #E2E8F0;">Hyperparameters</h4>
        <table style="width: 100%; color: #94A3B8; border-collapse: collapse;">
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.4rem;">Batch Size</td><td>16</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.4rem;">Optimizer</td><td>AdamW</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.4rem;">LR (backbone)</td><td>5e-5</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.4rem;">LR (head)</td><td>1e-3</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.4rem;">Scheduler</td><td>Warmup(3ep) + CosineAnnealing</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.4rem;">Epochs</td><td>50 (early stop=10)</td>
            </tr>
            <tr>
                <td style="padding: 0.4rem;">Loss</td><td>BCEWithLogitsLoss</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="result-card">
        <h4 style="color: #E2E8F0;">Dataset</h4>
        <table style="width: 100%; color: #94A3B8; border-collapse: collapse;">
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.4rem;">140k Real vs Fake Faces</td><td>140,000 images</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.4rem;">Train split</td><td>100,000 images</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.4rem;">Validation split</td><td>20,000 images</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.4rem;">Test split</td><td>20,000 images</td>
            </tr>
            <tr style="border-bottom: 1px solid #1E293B;">
                <td style="padding: 0.4rem;">Augmentation</td><td>JPEG, GaussianBlur, RandomErasing</td>
            </tr>
            <tr>
                <td style="padding: 0.4rem;">AMP + EMA</td><td>Mixed precision + EMA(0.999)</td>
            </tr>
        </table>
    </div>
    """, unsafe_allow_html=True)

# ── Limitations ─────────────────────────────────────────────────────
st.markdown("## ⚠️ Limitations")

st.markdown("""
<div class="result-card">
    <ul style="color: #94A3B8; line-height: 2;">
        <li>Cannot detect <strong>audio deepfakes</strong> — visual only in v1.0</li>
        <li>CGI or illustrated content produces <strong>unreliable scores</strong></li>
        <li>Cannot identify the <strong>specific generative model</strong> used</li>
        <li>Current pipeline focuses on <strong>faces</strong> — full-image analysis is less accurate</li>
        <li>Output is a probabilistic score — <strong>not a court-admissible verdict</strong></li>
        <li>Extremely compressed images (JPEG q&lt;40) significantly <strong>degrade frequency features</strong></li>
    </ul>
</div>
""", unsafe_allow_html=True)

# ── Credits ─────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align: center; padding: 2rem 0; color: #64748B;">
    <p><strong style="color: #E2E8F0;">DeepTrace v1.1</strong></p>
    <p>AI-Powered Deepfake Detection Platform</p>
    <p>Author: <strong>Shubham Swain</strong></p>
    <p>Institution: UPES, Dehradun — CSDS3002P</p>
    <p>Date: April 2026</p>
    <p style="margin-top: 1rem;">
        <a href="https://pytorch.org" style="color: #60A5FA;">PyTorch</a> ·
        <a href="https://fastapi.tiangolo.com" style="color: #60A5FA;">FastAPI</a> ·
        <a href="https://streamlit.io" style="color: #60A5FA;">Streamlit</a> ·
        <a href="https://arxiv.org/abs/1901.08971" style="color: #60A5FA;">FaceForensics++</a>
    </p>
</div>
""", unsafe_allow_html=True)
