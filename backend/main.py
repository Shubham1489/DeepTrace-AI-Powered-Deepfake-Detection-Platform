"""
DeepTrace FastAPI Backend — Main Application Entry Point.

Initialises the FastAPI app, loads the AI model on startup,
registers routers, and serves static files.
"""

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.config import MODEL_WEIGHTS_PATH, DEVICE, BASE_DIR
from backend.models.database import init_db
from backend.routers import auth, detect, history
from backend.schemas import HealthResponse


# ── Lifespan — Model Loading ────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load AI model on startup, cleanup on shutdown."""
    print("🚀 DeepTrace Backend starting...")

    # Initialize database
    await init_db()
    print("✅ Database initialised")

    # Load inference engine
    try:
        from ai_model.inference.engine import InferenceEngine
        engine = InferenceEngine(
            weights_path=MODEL_WEIGHTS_PATH,
            device=DEVICE,
        )
        detect.set_inference_engine(engine)
        app.state.engine = engine
        print(f"✅ Model loaded on {DEVICE}")
    except Exception as e:
        print(f"⚠️  Model loading failed: {e}")
        print("   Backend will run without inference capability")
        app.state.engine = None

    yield

    # Cleanup
    print("🛑 DeepTrace Backend shutting down...")


# ── App Instance ─────────────────────────────────────────────────────

app = FastAPI(
    title="DeepTrace API",
    description="AI-Powered Deepfake Detection Platform — REST API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS ─────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files ─────────────────────────────────────────────────────
static_dir = os.path.join(BASE_DIR, "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# ── Routers ──────────────────────────────────────────────────────────
app.include_router(auth.router, prefix="/api/v1")
app.include_router(detect.router, prefix="/api/v1")
app.include_router(history.router, prefix="/api/v1")


# ── Health Endpoints ─────────────────────────────────────────────────

@app.get("/api/v1/health", response_model=HealthResponse, tags=["Health"])
async def health():
    """Check API health status."""
    engine = getattr(app.state, "engine", None)
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        model_loaded=engine is not None,
        device=DEVICE,
    )


@app.get("/", tags=["Root"])
async def root():
    return {
        "name": "DeepTrace API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
