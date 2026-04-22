"""
DeepTrace Backend Configuration.

Loads settings from environment variables with sensible defaults.
"""

import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
MODEL_WEIGHTS_PATH = os.getenv(
    "MODEL_WEIGHTS_PATH",
    str(PROJECT_ROOT / "ai_model" / "weights" / "deeptrace_dualstream_v1.pth"),
)
UPLOAD_DIR = os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads"))
HEATMAP_DIR = os.getenv("HEATMAP_DIR", str(BASE_DIR / "static" / "heatmaps"))
FFT_DIR = os.getenv("FFT_DIR", str(BASE_DIR / "static" / "fft"))

# ── Database ─────────────────────────────────────────────────────────
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite+aiosqlite:///{BASE_DIR / 'deeptrace.db'}"
)

# ── Auth ─────────────────────────────────────────────────────────────
SECRET_KEY = os.getenv("SECRET_KEY", "deeptrace-dev-secret-key-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 15
REFRESH_TOKEN_EXPIRE_DAYS = 7

# ── Rate Limiting ────────────────────────────────────────────────────
RATE_LIMIT_FREE = 100       # requests per hour
RATE_LIMIT_PRO = 10000
RATE_LIMIT_ANONYMOUS = 10

# ── File Limits ──────────────────────────────────────────────────────
MAX_IMAGE_SIZE_MB = 20
MAX_VIDEO_SIZE_MB = 500
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/avi", "video/quicktime", "video/x-matroska", "video/webm"}

# ── Inference ────────────────────────────────────────────────────────
DEVICE = os.getenv("DEVICE", "cpu")  # "cpu" or "cuda"

# ── Create directories ──────────────────────────────────────────────
for d in [UPLOAD_DIR, HEATMAP_DIR, FFT_DIR]:
    os.makedirs(d, exist_ok=True)
