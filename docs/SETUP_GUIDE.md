# 🚀 DeepTrace Setup & Deployment Guide

> Step-by-step guide for local development, production deployment, and Docker setup.

---

## Table of Contents

- [Prerequisites](#prerequisites)
- [Local Development Setup](#local-development-setup)
- [Running the Application](#running-the-application)
- [GPU Acceleration](#gpu-acceleration)
- [Docker Deployment](#docker-deployment)
- [Environment Configuration](#environment-configuration)
- [Troubleshooting](#troubleshooting)

---

## Prerequisites

### System Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| **OS** | Windows 10, Ubuntu 20.04, macOS 12 | Windows 11, Ubuntu 22.04 |
| **Python** | 3.11+ | 3.13 |
| **RAM** | 8 GB | 16 GB |
| **Disk** | 5 GB free | 10 GB free |
| **GPU** | Not required | NVIDIA RTX 3050+ (6GB VRAM) |

### Software Dependencies

- Python 3.11+ — [Download](https://python.org/downloads)
- Git — [Download](https://git-scm.com/downloads)
- pip (included with Python)
- Docker (optional, for containerised deployment)

---

## Local Development Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/shubham-swain/deeptrace.git
cd deeptrace
```

### Step 2: Create Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- **PyTorch** (CPU by default)
- **torchvision** (EfficientNet-B0)
- **facenet-pytorch** (MTCNN face detection)
- **streamlit** (frontend)
- **FastAPI + uvicorn** (backend)
- **plotly, matplotlib, seaborn** (visualisation)
- **SQLAlchemy + aiosqlite** (database)

### Step 4: Configure Environment

```bash
cp .env.example .env
```

Edit `.env` for your setup:
```env
# Device: "cpu" or "cuda"
DEVICE=cpu

# Secret key for JWT (CHANGE IN PRODUCTION)
SECRET_KEY=your-secret-key-here

# Model weights path (default is correct for standard setup)
MODEL_WEIGHTS_PATH=ai_model/weights/deeptrace_dualstream_v1.pth
```

### Step 5: Verify Installation

```bash
python test_engine.py
```

Expected output:
```
Loading inference engine...
[OK] Loaded model weights from ai_model\weights\deeptrace_dualstream_v1.pth

Creating test image...
Running inference...

==================================================
INFERENCE TEST RESULTS
==================================================
Verdict:     REAL
Score:       0.0
Confidence:  1.0
Latency:     2596ms
Face Found:  False
Heatmap:     Generated
FFT Map:     Generated
FFT Anomaly: Generated
==================================================
All tests passed!
```

---

## Running the Application

### Option 1: Streamlit Frontend (Recommended)

```bash
python -m streamlit run streamlit_app/app.py
```

Opens at: **http://localhost:8501**

Features accessible:
- 🔍 Image Analysis — Upload and detect
- 🎥 Video Analysis — Frame-by-frame with timeline
- 📷 Live Webcam — Camera capture and analyse
- 📊 History — Session analysis history
- ℹ️ About — Methodology and architecture

### Option 2: FastAPI Backend Only

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Opens at: **http://localhost:8000**
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Health: http://localhost:8000/api/v1/health

### Option 3: Both Simultaneously

Terminal 1:
```bash
python -m streamlit run streamlit_app/app.py
```

Terminal 2:
```bash
uvicorn backend.main:app --reload --port 8000
```

---

## GPU Acceleration

### NVIDIA CUDA Setup

1. Install NVIDIA drivers for your GPU
2. Install CUDA-enabled PyTorch:

```bash
# Uninstall CPU-only PyTorch
pip uninstall torch torchvision

# Install CUDA version (adjust cu128 to your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

3. Set device in `.env`:
```env
DEVICE=cuda
```

4. Verify GPU is detected:
```python
import torch
print(torch.cuda.is_available())        # True
print(torch.cuda.get_device_name(0))    # e.g., "NVIDIA GeForce RTX 4050"
```

### GPU Memory Requirements

| Batch Size | VRAM Required |
|------------|---------------|
| 1 (inference) | ~2 GB |
| 8 (training) | ~4 GB |
| 16 (training) | ~6 GB |
| 32 (training) | ~10 GB |

---

## Docker Deployment

### Build and Run

```bash
docker-compose up -d --build
```

### Service URLs

| Service | URL | Port |
|---------|-----|------|
| Streamlit | http://localhost:8501 | 8501 |
| FastAPI | http://localhost:8000 | 8000 |

### Docker Compose Configuration

```yaml
# docker-compose.yml
version: '3.8'
services:
  streamlit:
    build:
      context: .
      dockerfile: Dockerfile.streamlit
    ports:
      - "8501:8501"
    volumes:
      - ./ai_model/weights:/app/ai_model/weights
    environment:
      - DEVICE=cpu
    restart: unless-stopped

  backend:
    build:
      context: .
      dockerfile: Dockerfile.backend
    ports:
      - "8000:8000"
    volumes:
      - ./ai_model/weights:/app/ai_model/weights
      - ./backend/deeptrace.db:/app/backend/deeptrace.db
    environment:
      - DEVICE=cpu
      - SECRET_KEY=${SECRET_KEY:-change-me-in-production}
    restart: unless-stopped
```

### Stop Services

```bash
docker-compose down
```

---

## Environment Configuration

### All Configuration Variables

| Variable | Default | Required | Description |
|----------|---------|----------|-------------|
| `MODEL_WEIGHTS_PATH` | `ai_model/weights/deeptrace_dualstream_v1.pth` | No | Path to trained model weights |
| `DEVICE` | `cpu` | No | Inference device (`cpu` or `cuda`) |
| `SECRET_KEY` | `deeptrace-dev-secret-key` | **Yes (production)** | JWT signing secret |
| `DATABASE_URL` | `sqlite+aiosqlite:///backend/deeptrace.db` | No | Database connection string |
| `UPLOAD_DIR` | `backend/uploads` | No | Directory for uploaded files |
| `HEATMAP_DIR` | `backend/static/heatmaps` | No | Heatmap output directory |
| `FFT_DIR` | `backend/static/fft` | No | FFT map output directory |

### Production Checklist

- [ ] Change `SECRET_KEY` to a strong random value
- [ ] Set `DEVICE=cuda` if GPU available
- [ ] Configure a proper database (PostgreSQL) via `DATABASE_URL`
- [ ] Set up reverse proxy (nginx) for HTTPS
- [ ] Enable CORS restrictions (update `allow_origins` in `main.py`)
- [ ] Set up logging (structured JSON logging)
- [ ] Configure file upload limits at proxy level

---

## Troubleshooting

### Common Issues

#### "No module named streamlit"
```bash
pip install streamlit
```

#### "Model weights not found"
Ensure the weights file exists:
```bash
ls ai_model/weights/deeptrace_dualstream_v1.pth
```

If missing, train the model:
```bash
python train_local.py
```

#### "CUDA out of memory"
Reduce batch size or use CPU:
```env
DEVICE=cpu
```

#### "state_dict key mismatch"
The model architecture must match the trained weights. Ensure `ai_model/model/frequency_cnn.py` uses the **5-layer block architecture** (v1.1). If you get errors like `Missing key(s)` or `Unexpected key(s)`, the architecture code was modified after training.

#### "set_page_config can only be called once"
This is a Streamlit limitation. The `set_page_config()` call is in `app.py` only. Never add it to individual pages.

#### Port already in use
```bash
# Find process using port 8501
netstat -ano | findstr :8501

# Kill it (Windows)
taskkill /PID <PID> /F
```

#### Slow inference on CPU
First inference is always slower (model loading). Subsequent runs use cached model:
- First run: ~3-5 seconds
- Subsequent: ~1-2 seconds
- With GPU: <100ms

---

## Model Training

### Quick Training (Local)

```bash
python train_local.py
```

The script automatically:
1. Downloads the **140k Real vs Fake Faces** dataset via KaggleHub
2. Sets up proper train/valid/test splits
3. Trains with AMP, EMA, gradient clipping
4. Saves the best model to `ai_model/weights/deeptrace_dualstream_v1.pth`

### Jupyter Notebook Training

```bash
pip install ipykernel
python -m ipykernel install --user --name deeptrace
jupyter notebook notebooks/DeepTrace_Model_Training.ipynb
```

---

*DeepTrace Setup Guide — April 2026*
