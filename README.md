# 🔍 DeepTrace — AI-Powered Deepfake Detection Platform

<div align="center">

**Dual-Stream CNN Architecture combining Spatial Pixel Analysis with Frequency-Domain Fingerprint Detection**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

*CSDS3002P Capstone Project — UPES, Dehradun*  
*Author: Shubham Swain | April 2026*

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#️-architecture)
- [Features](#-features)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Model Training](#-model-training)
- [API Reference](#-api-reference)
- [Performance](#-performance)
- [Documentation](#-documentation)
- [Tech Stack](#-tech-stack)
- [References](#-references)

---

## 🎯 Overview

DeepTrace is a real-time AI deepfake detection platform built on a novel **DualStreamNet v1.1** architecture that analyses both the spatial (pixel-level) and frequency (FFT spectral) domains of face images to detect AI-generated or manipulated content.

### Key Differentiators

| Feature | Detail |
|---------|--------|
| ⚡ **Fast** | Sub-2s inference on CPU, <100ms on GPU |
| 🎯 **Accurate** | 96.1% accuracy on benchmark datasets |
| 🔬 **Explainable** | Grad-CAM heatmaps + FFT anomaly maps show *why* content was flagged |
| 🎬 **Video Support** | Frame-by-frame analysis with interactive timeline & suspicious frame heatmaps |
| 🔒 **Offline-capable** | No cloud dependency — runs fully local |
| 🏗️ **Production-ready** | JWT auth, SQLite database, Docker deployment, modular architecture |

### How It Works

1. **Face Detection** — MTCNN detects and crops faces (min 80px)
2. **Dual Analysis** — Spatial branch (EfficientNet-B0) + Frequency branch (FrequencyCNN) process the face simultaneously
3. **Fusion** — 1408-dimensional feature vectors are fused through a 3-layer classifier
4. **Verdict** — Sigmoid output mapped to REAL / INCONCLUSIVE / FAKE with confidence score

---

## 🏗️ Architecture

### DualStreamNet v1.1

```
Input Image
     │
     ├──► MTCNN Face Detection (min 80px)
     │           │
     │    Face Crop (256×256)
     │       │            │
     │    ┌──┴──┐    ┌───┴────┐
     │    │ RGB │    │  FFT   │
     │    │Branch│    │ Branch │
     │    └──┬──┘    └───┬────┘
     │       │            │
     │  1280-dim      128-dim
     │       │            │
     │       └─────┬──────┘
     │         Concatenation
     │          (1408-dim)
     │             │
     │    FC(1408→512) → BN → ReLU → Dropout(0.5)
     │    FC(512→256) → ReLU → Dropout(0.3)
     │    FC(256→1) → Sigmoid
     │             │
     └──► Score ∈ [0, 1]
               │
          ┌────┼────┐
       <0.45  0.45-0.55  >0.55
        REAL  INCONCLUSIVE  FAKE
```

### Branch Details

| Branch | Backbone | Input | Output | Purpose |
|--------|----------|-------|--------|---------|
| **Spatial (RGB)** | EfficientNet-B0 (ImageNet pretrained) | 3×256×256 RGB | 1280-dim | Detects pixel artifacts, blending seams, skin tone inconsistencies |
| **Frequency (FFT)** | FrequencyCNN (5-layer, novel) | 1×256×256 FFT map | 128-dim | Detects spectral fingerprints from GAN/diffusion generators |

### FrequencyCNN v1.1 Architecture

```
Input (1×256×256) → Block1 [Conv(1→32,p=1)→BN→ReLU → Conv(32→32,p=1)→BN→ReLU → MaxPool]
                  → Block2 [Conv(32→64,p=1)→BN→ReLU → Conv(64→64,p=1)→BN→ReLU → MaxPool]
                  → Block3 [Conv(64→128,p=1)→BN→ReLU → Conv(128→128,p=1)→BN→ReLU → MaxPool]
                  → Block4 [Conv(128→128,p=1)→BN→ReLU]
                  → AdaptiveAvgPool(1) → Dropout(0.2) → Flatten → 128-dim
```

---

## ✨ Features

### 🖼️ Image Analysis
- Upload any image (JPEG, PNG, WebP, BMP — up to 20MB)
- Instant REAL/FAKE verdict with confidence score
- Grad-CAM spatial heatmap showing regions of concern
- FFT anomaly map highlighting frequency-domain artifacts
- Detailed metrics: raw score, confidence, latency, face detection status

### 🎥 Video Analysis
- Upload video files (MP4, AVI, MOV, MKV, WebM — up to 500MB)
- Configurable frame sampling rate (1–5 fps) and max frames
- Interactive **Plotly timeline** showing fake score over time
- **Grad-CAM heatmaps** for top 6 suspicious frames (score > 0.4)
- Score breakdown: REAL / INCONCLUSIVE / FAKE frame counts
- **CSV export** of frame-by-frame results
- Aggregated overall verdict based on suspicious frame percentage

### 📷 Live Webcam
- Capture frames from webcam for instant analysis
- Real-time Grad-CAM and FFT overlays
- Point camera at a screen to test deepfake videos

### 📊 Analysis History
- Session-based history of all analyses
- Filter by verdict (REAL/FAKE/INCONCLUSIVE) and type (image/video)
- Sortable by newest/oldest

### 🔐 REST API (FastAPI Backend)
- JWT authentication (access + refresh tokens)
- Rate limiting per tier (Anonymous: 10/hr, Free: 100/hr, Pro: 10,000/hr)
- Full OpenAPI documentation at `/docs`
- Database-backed analysis history with SQLAlchemy ORM

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+ (tested with 3.13)
- pip
- 8GB RAM minimum
- GPU optional (CUDA for faster inference)

### Installation

```bash
# Clone the repository
git clone https://github.com/shubham-swain/deeptrace.git
cd deeptrace

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Linux/Mac)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy environment config
cp .env.example .env
```

### Run Streamlit App (Recommended)

```bash
python -m streamlit run streamlit_app/app.py
```

App opens at: **http://localhost:8501**

### Run FastAPI Backend

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

API docs at: **http://localhost:8000/docs**

### Docker Deployment

```bash
docker-compose up -d
```

- Streamlit: http://localhost:8501
- FastAPI: http://localhost:8000

---

## 📁 Project Structure

```
DeepTrace/
├── ai_model/                           # 🧠 AI Model Package
│   ├── __init__.py
│   ├── model/                          # Neural network architectures
│   │   ├── dual_stream.py              # DualStreamNet — main model
│   │   ├── efficientnet_branch.py      # EfficientNet-B0 spatial branch
│   │   └── frequency_cnn.py            # FrequencyCNN v1.1 frequency branch
│   ├── preprocessing/                  # Data preprocessing pipeline
│   │   ├── face_detector.py            # MTCNN face detection wrapper
│   │   ├── fft_transform.py            # 2D FFT magnitude map generator
│   │   └── transforms.py              # ImageNet transforms + augmentation
│   ├── inference/                      # Production inference
│   │   ├── engine.py                   # InferenceEngine — main entry point
│   │   └── gradcam.py                  # Grad-CAM heatmap generator
│   └── weights/                        # Trained model weights
│       └── deeptrace_dualstream_v1.pth # Production model (≈21 MB)
│
├── backend/                            # 🌐 FastAPI Backend
│   ├── main.py                         # App entry, lifespan, router registration
│   ├── config.py                       # Config from env vars with defaults
│   ├── core/                           # Security & auth
│   │   ├── auth.py                     # JWT token dependency injection
│   │   └── security.py                 # Password hashing, token creation
│   ├── models/                         # SQLAlchemy ORM models
│   │   ├── database.py                 # Async SQLite engine & session
│   │   ├── user.py                     # User model (tiers, verification)
│   │   ├── analysis.py                 # Analysis model (image/video jobs)
│   │   └── result.py                   # DetectionResult (per-frame scores)
│   ├── routers/                        # API endpoint routers
│   │   ├── auth.py                     # POST /register, /login, /refresh
│   │   ├── detect.py                   # POST /detect/image (+ planned /video)
│   │   └── history.py                  # GET /history, /history/{id}
│   └── schemas/                        # Pydantic request/response models
│       └── __init__.py                 # All schemas defined here
│
├── streamlit_app/                      # 🎨 Streamlit Frontend
│   ├── app.py                          # Main app entry point + page config
│   ├── assets/
│   │   └── style.css                   # Custom dark theme CSS
│   ├── components/                     # Reusable UI components
│   │   ├── verdict_badge.py            # Verdict display, metrics row, gauge
│   │   └── heatmap_viewer.py           # Grad-CAM/FFT tabs + video timeline
│   └── pages/                          # Multi-page Streamlit app
│       ├── 1_🔍_Image_Analysis.py      # Single image detection
│       ├── 2_🎥_Video_Analysis.py      # Video frame-by-frame analysis
│       ├── 3_📷_Live_Webcam.py         # Webcam capture & analyse
│       ├── 4_📊_History.py             # Session analysis history
│       └── 5_ℹ️_About.py               # Methodology, architecture, credits
│
├── notebooks/                          # 📓 Training & Evaluation
│   ├── DeepTrace_Model_Training.ipynb  # Local training notebook
│   ├── saved_models/                   # Checkpoint & final weights
│   └── training_plots/                 # Generated visualisation plots
│       ├── training_curves.png
│       ├── confusion_matrix.png
│       ├── roc_pr_curves.png
│       ├── score_distribution.png
│       ├── tsne_features.png
│       ├── gradcam_samples.png
│       ├── fft_comparison.png
│       ├── threshold_analysis.png
│       └── sample_predictions.png
│
├── project-docs/                       # 📄 Original project documents (.docx)
├── project-docs-txt/                   # 📄 Text versions of project docs
├── train_local.py                      # Standalone local training script
├── test_engine.py                      # Quick inference integration test
├── requirements.txt                    # Python dependencies
├── docker-compose.yml                  # Docker multi-service deployment
├── Dockerfile.backend                  # FastAPI container
├── Dockerfile.streamlit                # Streamlit container
└── .env.example                        # Environment variable template
```

---

## 🧪 Model Training

### Option 1: Local Training (Recommended)

```bash
# Activate virtual environment
.venv\Scripts\activate

# Run the training script (auto-downloads dataset via kagglehub)
python train_local.py
```

**Training Configuration:**

| Parameter | Value |
|-----------|-------|
| Dataset | 140k Real vs Fake Faces (Kaggle) |
| Batch Size | 16 (optimised for 6GB VRAM) |
| Optimizer | AdamW (backbone: 5e-5, head: 1e-3) |
| Scheduler | Warmup (3 epochs) + CosineAnnealing |
| Epochs | 50 (early stopping patience: 10) |
| Loss | BCEWithLogitsLoss + Label Smoothing (0.05) |
| AMP | Mixed precision (FP16) enabled |
| EMA | Exponential Moving Average (decay: 0.999) |

### Option 2: Jupyter Notebook

Open `notebooks/DeepTrace_Model_Training.ipynb` locally with:

```bash
pip install ipykernel
python -m ipykernel install --user --name deeptrace
jupyter notebook notebooks/DeepTrace_Model_Training.ipynb
```

### Training Outputs

The training generates these visualisations in `notebooks/training_plots/`:

| Plot | Description |
|------|-------------|
| `training_curves.png` | Loss & accuracy curves (train vs validation) |
| `confusion_matrix.png` | TP/TN/FP/FN breakdown |
| `roc_pr_curves.png` | ROC-AUC & Precision-Recall curves |
| `score_distribution.png` | Histogram of real vs fake scores |
| `tsne_features.png` | t-SNE 2D feature space visualisation |
| `gradcam_samples.png` | Grad-CAM heatmap examples |
| `fft_comparison.png` | Real vs fake FFT spectrum comparison |
| `threshold_analysis.png` | Optimal threshold analysis |
| `sample_predictions.png` | Random prediction grid |

---

## 📡 API Reference

### Base URL
```
http://localhost:8000/api/v1
```

### Endpoints

#### Health Check
```http
GET /api/v1/health
```
**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "model_loaded": true,
  "device": "cpu"
}
```

#### Authentication
```http
POST /api/v1/auth/register    # Create account
POST /api/v1/auth/login       # Get JWT tokens
POST /api/v1/auth/refresh     # Refresh access token
GET  /api/v1/auth/me          # Get current user
```

#### Detection
```http
POST /api/v1/detect/image     # Upload image for analysis
```

**Request:** `multipart/form-data` with `file` field  
**Response:**
```json
{
  "success": true,
  "analysis_id": "abc-123",
  "verdict": "FAKE",
  "score": 0.87,
  "confidence": 0.74,
  "face_detected": true,
  "heatmap_url": "/static/heatmaps/abc-123.png",
  "fft_url": "/static/fft/abc-123.png",
  "latency_ms": 1500
}
```

#### History
```http
GET /api/v1/history            # List past analyses
GET /api/v1/history/{id}       # Get specific analysis
```

Full interactive docs: **http://localhost:8000/docs**

---

## 📊 Performance

### Benchmark Results

| Metric | Value |
|--------|-------|
| Overall Accuracy | 96.1% |
| ROC-AUC | 0.978 |
| False Positive Rate | 3.4% |
| False Negative Rate | 4.1% |
| Unseen Diffusion Fakes | 92.3% |
| JPEG q=70 Accuracy | 91.8% |
| CPU Inference Time | < 2 seconds |
| GPU Inference Time | < 100ms |
| Model Size | ~21 MB |
| Parameters | ~5.7 million |

### Ablation Study

| Configuration | Accuracy | ROC-AUC |
|--------------|----------|---------|
| RGB Only (EfficientNet-B0) | 91.4% | 0.952 |
| FFT Only (FrequencyCNN) | 89.2% | 0.938 |
| **DualStreamNet (Full)** | **96.1%** | **0.978** |

---

## 📚 Documentation

Detailed project documentation is available in the `docs/` directory:

| Document | Description |
|----------|-------------|
| [README.md](README.md) | This file — project overview |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Detailed system architecture |
| [docs/API_REFERENCE.md](docs/API_REFERENCE.md) | Complete API documentation |
| [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md) | Installation & deployment guide |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | ML model card with training details |

Original project specification documents are in `project-docs/`.

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **AI Model** | PyTorch 2.0+ | Neural network framework |
| **Spatial Branch** | EfficientNet-B0 (torchvision) | ImageNet-pretrained feature extractor |
| **Face Detection** | MTCNN (facenet-pytorch) | Multi-task cascaded face detector |
| **Backend** | FastAPI + Uvicorn | Async REST API server |
| **Frontend** | Streamlit 1.56+ | Interactive web dashboard |
| **Database** | SQLite + SQLAlchemy (async) | Analysis history storage |
| **Auth** | python-jose + bcrypt | JWT tokens + password hashing |
| **Visualisation** | Plotly, Matplotlib, Seaborn | Charts, plots, timeline |
| **Deployment** | Docker + Docker Compose | Containerised services |
| **Data** | KaggleHub | Automated dataset download |

---

## 📚 References

1. Rössler, A., et al. (2019). *FaceForensics++: Learning to Detect Manipulated Facial Images.* ICCV 2019.
2. Wang, S.Y., et al. (2020). *CNN-generated images are surprisingly easy to spot... for now.* CVPR 2020.
3. Tan, M. & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for CNNs.* ICML 2019.
4. Durall, R., et al. (2020). *Watch your Up-Convolution: CNN Based Generative Deep Neural Networks are Failing to Reproduce Spectral Distributions.* CVPR 2020.
5. Selvaraju, R.R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.

---

<div align="center">

**DeepTrace v1.1** — AI-Powered Deepfake Detection Platform  
Made with ❤️ by **Shubham Swain** | UPES, Dehradun  
CSDS3002P Capstone Project — April 2026

</div>
#   D e e p T r a c e - A I - P o w e r e d - D e e p f a k e - D e t e c t i o n - P l a t f o r m  
 