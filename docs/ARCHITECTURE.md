# 🏗️ DeepTrace System Architecture

> Detailed architecture documentation for the DeepTrace AI-Powered Deepfake Detection Platform.

---

## Table of Contents

- [System Overview](#system-overview)
- [High-Level Architecture](#high-level-architecture)
- [AI Model Architecture](#ai-model-architecture)
- [Backend Architecture](#backend-architecture)
- [Frontend Architecture](#frontend-architecture)
- [Data Flow](#data-flow)
- [Security Architecture](#security-architecture)
- [Deployment Architecture](#deployment-architecture)

---

## System Overview

DeepTrace is a **three-tier application** consisting of:

1. **AI Model Layer** (`ai_model/`) — PyTorch-based DualStreamNet for deepfake detection
2. **Backend API Layer** (`backend/`) — FastAPI REST API with JWT authentication
3. **Frontend UI Layer** (`streamlit_app/`) — Streamlit interactive web dashboard

The frontend can operate **independently** (loading the AI model directly) or through the **backend API** for production deployments.

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    CLIENT LAYER                               │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │
│  │   Streamlit   │    │  REST Client │    │   Browser     │   │
│  │   Frontend    │    │  (Postman)   │    │  (/docs)      │   │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘   │
└─────────┼───────────────────┼───────────────────┼───────────┘
          │                   │                   │
          │ Direct Model      │ HTTP REST         │ HTTP REST
          │ Loading           │ API               │ API
          │                   │                   │
┌─────────▼───────────────────▼───────────────────▼───────────┐
│                    SERVICE LAYER                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              FastAPI Backend (Port 8000)               │   │
│  │  ┌──────────┐  ┌───────────┐  ┌──────────────────┐  │   │
│  │  │ Auth     │  │ Detection │  │ History           │  │   │
│  │  │ Router   │  │ Router    │  │ Router            │  │   │
│  │  └──────────┘  └─────┬─────┘  └──────────────────┘  │   │
│  └───────────────────────┼──────────────────────────────┘   │
└──────────────────────────┼──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                    AI MODEL LAYER                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │              InferenceEngine                          │   │
│  │  ┌─────────────┐  ┌───────────┐  ┌───────────────┐  │   │
│  │  │ Face Detect  │  │ DualStream│  │  Grad-CAM     │  │   │
│  │  │ (MTCNN)      │  │ Net v1.1  │  │  + FFT Maps   │  │   │
│  │  └─────────────┘  └───────────┘  └───────────────┘  │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                    DATA LAYER                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │ SQLite DB    │  │ Model Weights│  │ Static Assets    │   │
│  │ (deeptrace.db│  │ (.pth file)  │  │ (heatmaps, FFT)  │   │
│  └──────────────┘  └──────────────┘  └──────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## AI Model Architecture

### DualStreamNet v1.1

The core of DeepTrace is the DualStreamNet, a dual-branch convolutional neural network that processes both spatial and frequency-domain features.

#### Branch A — Spatial (EfficientNet-B0)

```
Input: RGB Image (3 × 256 × 256)
       │
       ▼
EfficientNet-B0 (ImageNet pretrained)
  ├── Blocks 1-4: FROZEN (retain ImageNet features)
  └── Blocks 5-7: FINE-TUNED (learn deepfake patterns)
       │
       ▼
AdaptiveAvgPool2d(1) → 1280-dimensional feature vector
```

**Purpose:** Detects pixel-level manipulation artifacts including:
- Blending seams and boundary artifacts
- Skin tone inconsistencies
- Asymmetric eye reflections
- Compression artifacts unique to AI generators

#### Branch B — Frequency (FrequencyCNN v1.1)

```
Input: FFT Log-Magnitude Map (1 × 256 × 256)
       │
       ▼
Block 1: [Conv(1→32, k=3, p=1) → BN → ReLU] × 2 → MaxPool(2)     → 32 × 128 × 128
Block 2: [Conv(32→64, k=3, p=1) → BN → ReLU] × 2 → MaxPool(2)    → 64 × 64 × 64
Block 3: [Conv(64→128, k=3, p=1) → BN → ReLU] × 2 → MaxPool(2)   → 128 × 32 × 32
Block 4: Conv(128→128, k=3, p=1) → BN → ReLU                      → 128 × 32 × 32
       │
       ▼
AdaptiveAvgPool2d(1) → Dropout(0.2) → 128-dimensional feature vector
```

**Purpose:** Detects frequency-domain fingerprints including:
- Periodic spectral patterns from convolutional generators
- Checkerboard artifacts in upsampling layers
- Missing high-frequency details (GAN smoothing)
- Abnormal DC component ratios

#### Fusion & Classifier Head

```
[1280-dim RGB] ⊕ [128-dim FFT] = 1408-dim fused vector
       │
       ▼
FC(1408 → 512) → BatchNorm1d → ReLU → Dropout(0.5)
FC(512 → 256) → ReLU → Dropout(0.3)
FC(256 → 1) → Sigmoid
       │
       ▼
Score ∈ [0, 1]
  < 0.45 → REAL
  0.45–0.55 → INCONCLUSIVE
  > 0.55 → FAKE
```

**Key Design Decisions:**
- **Kaiming initialisation** for all FC layers (stable convergence)
- **BatchNorm** after first FC layer (training stability)
- **Double dropout** (0.5 then 0.3) prevents overfitting on the large feature space
- **Thresholds** (0.45/0.55) provide a conservative inconclusive zone to reduce false positives

### Preprocessing Pipeline

```
Raw Image → MTCNN Face Detection → Face Crop (256×256) → ┬── RGB Transform (ImageNet normalisation)
                                                          └── FFT Transform (2D DFT + log + normalise)
```

#### FFT Transform Details
1. Convert face crop to grayscale
2. Apply 2D Discrete Fourier Transform
3. Shift zero frequency to centre (`fftshift`)
4. Compute log-magnitude: `log(1 + |F(u,v)|)`
5. Normalise to [0, 1]
6. Resize to 256×256

#### FFT Anomaly Detection
- Compute mean and standard deviation of magnitude spectrum
- Pixels with values > `mean + 2.5σ` are flagged as anomalous
- Anomalous regions coloured red and overlaid on original

### Grad-CAM Implementation

```
1. Register forward hook on EfficientNet-B0's last MBConv block
2. Register backward hook to capture gradients
3. Forward pass → get activation maps
4. Backward pass from output score → get gradients
5. Global Average Pool gradients → channel weights
6. Weighted sum of activation maps → ReLU → normalise
7. Resize to image dimensions → apply "jet" colourmap → blend (α=0.5)
```

---

## Backend Architecture

### FastAPI Application

```
backend/
├── main.py              # App factory, lifespan (model loading), router registration
├── config.py            # Environment-based configuration
├── core/
│   ├── auth.py          # JWT dependency injection (get_current_user, get_optional_user)
│   └── security.py      # bcrypt hashing, JWT creation/verification
├── models/
│   ├── database.py      # Async SQLite engine (aiosqlite)
│   ├── user.py          # User ORM model
│   ├── analysis.py      # Analysis ORM model
│   └── result.py        # DetectionResult ORM model
├── routers/
│   ├── auth.py          # POST /register, /login, /refresh, GET /me
│   ├── detect.py        # POST /detect/image
│   └── history.py       # GET /history, GET /history/{id}
└── schemas/
    └── __init__.py      # Pydantic request/response models
```

### Database Schema

```
┌─────────────────┐     ┌──────────────────┐     ┌───────────────────┐
│     users        │     │    analyses       │     │ detection_results  │
├─────────────────┤     ├──────────────────┤     ├───────────────────┤
│ id (PK)         │     │ id (PK)          │     │ id (PK)           │
│ email (unique)  │◄────│ user_id (FK)     │     │ analysis_id (FK)  │
│ password_hash   │     │ type             │────►│ frame_index       │
│ full_name       │     │ status           │     │ score             │
│ tier            │     │ file_path        │     │ verdict           │
│ email_verified  │     │ file_size_bytes  │     │ face_detected     │
│ created_at      │     │ file_mime_type   │     │ heatmap_path      │
│ avatar_url      │     │ overall_verdict  │     │ fft_map_path      │
└─────────────────┘     │ overall_score    │     │ face_bbox         │
                        │ processing_ms   │     └───────────────────┘
                        │ created_at      │
                        │ completed_at    │
                        │ error_message   │
                        └──────────────────┘
```

### Authentication Flow

```
Client → POST /auth/register → Create user → Return user data
Client → POST /auth/login → Verify password → Return {access_token, refresh_token}
Client → POST /detect/image + Authorization: Bearer <token> → Analyse image → Store result → Return verdict
Client → POST /auth/refresh + refresh_token → Verify → Return new access_token
```

- **Access Token:** 15 minutes TTL (HS256 JWT)
- **Refresh Token:** 7 days TTL (HS256 JWT)
- **Password:** bcrypt hashed (12 rounds)

### Rate Limiting

| Tier | Requests/Hour |
|------|--------------|
| Anonymous | 10 |
| Free | 100 |
| Pro | 10,000 |

---

## Frontend Architecture

### Streamlit Multi-Page App

```
streamlit_app/
├── app.py                        # Entry point + page config + sidebar
├── assets/style.css              # Dark theme CSS (glassmorphism)
├── components/
│   ├── verdict_badge.py          # Verdict display + metrics + gauge
│   └── heatmap_viewer.py         # Grad-CAM/FFT tabs + Plotly timeline
└── pages/
    ├── 1_🔍_Image_Analysis.py    # Image upload & analysis
    ├── 2_🎥_Video_Analysis.py    # Video frame-by-frame
    ├── 3_📷_Live_Webcam.py       # Camera capture
    ├── 4_📊_History.py           # Session history
    └── 5_ℹ️_About.py             # Documentation
```

### Model Loading Strategy

Each page uses a 2-tier fallback to load the trained model:

1. **Tier 1:** Load from `backend/config.py` → `MODEL_WEIGHTS_PATH` + `DEVICE`
2. **Tier 2:** Direct path fallback → `ai_model/weights/deeptrace_dualstream_v1.pth` on CPU

Models are cached via `@st.cache_resource` so they load only once per Streamlit session.

### UI Design System

- **Theme:** Custom dark mode with glassmorphism
- **Colour Palette:** Slate backgrounds, blue accents, green/red/yellow verdicts
- **Typography:** System fonts with monospace for technical data
- **Components:** Reusable verdict badges, metric cards, confidence gauges

---

## Data Flow

### Image Analysis Flow

```
User uploads image
       │
       ▼
Streamlit reads file → PIL Image
       │
       ▼
InferenceEngine.analyse_image()
  ├── MTCNN face detection → crop (256×256)
  ├── RGB transform → (1, 3, 256, 256) tensor
  ├── FFT transform → (1, 1, 256, 256) tensor
  ├── DualStreamNet forward pass → raw score
  ├── Grad-CAM generate_overlay() → heatmap image
  ├── FFT anomaly detection → anomaly map
  └── Return {verdict, score, confidence, heatmap, fft_map, fft_anomaly, latency_ms}
       │
       ▼
Streamlit renders:
  ├── Verdict badge (REAL/FAKE/INCONCLUSIVE)
  ├── Confidence gauge
  ├── Metrics row (score, confidence, latency, face detected)
  └── Forensic evidence tabs (Grad-CAM, FFT, Original)
```

### Video Analysis Flow

```
User uploads video + sets sampling rate
       │
       ▼
OpenCV VideoCapture → extract frames at N fps
       │
       ▼
For each sampled frame:
  ├── InferenceEngine.analyse_video_frame() → lightweight analysis
  ├── Store {timestamp, score, verdict, confidence}
  └── If score > 0.4 → save frame as "suspicious"
       │
       ▼
Aggregate results:
  ├── avg_score, max_score, fake_frame_percentage
  ├── Overall verdict (>30% fake → FAKE, >10% → INCONCLUSIVE)
  └── Sort suspicious frames by score
       │
       ▼
For top 6 suspicious frames:
  └── InferenceEngine.analyse_image() with heatmap + FFT
       │
       ▼
Streamlit renders:
  ├── Overall verdict badge
  ├── Summary metrics (frames, suspicious, avg score, etc.)
  ├── Plotly interactive timeline
  ├── Score breakdown (REAL/INCONCLUSIVE/FAKE counts)
  ├── Suspicious frame heatmaps (expandable)
  ├── Frame-by-frame data table
  └── CSV download button
```

---

## Deployment Architecture

### Docker Compose

```yaml
services:
  streamlit:
    build: Dockerfile.streamlit
    ports: ["8501:8501"]
    volumes: [./ai_model/weights:/app/ai_model/weights]
    
  backend:
    build: Dockerfile.backend
    ports: ["8000:8000"]
    volumes: [./ai_model/weights:/app/ai_model/weights]
    environment:
      - DEVICE=cpu
      - SECRET_KEY=production-secret
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_WEIGHTS_PATH` | `ai_model/weights/deeptrace_dualstream_v1.pth` | Path to trained weights |
| `DEVICE` | `cpu` | Inference device (`cpu` or `cuda`) |
| `SECRET_KEY` | dev key | JWT signing key |
| `DATABASE_URL` | `sqlite+aiosqlite:///deeptrace.db` | Database connection |
| `UPLOAD_DIR` | `backend/uploads` | File upload directory |

---

*Last updated: April 2026 — DeepTrace v1.1*
