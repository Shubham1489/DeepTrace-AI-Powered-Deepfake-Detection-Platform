"""
Detection router — image and video analysis endpoints.
"""

import os
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession
from PIL import Image
import numpy as np

from backend.config import (
    UPLOAD_DIR, HEATMAP_DIR, FFT_DIR,
    MAX_IMAGE_SIZE_MB, ALLOWED_IMAGE_TYPES,
)
from backend.core.auth import get_optional_user
from backend.models.database import get_db
from backend.models.user import User
from backend.models.analysis import Analysis
from backend.models.result import DetectionResult
from backend.schemas import DetectionResponse, ErrorResponse

router = APIRouter(prefix="/detect", tags=["Detection"])

# Inference engine — loaded at app startup via lifespan
_engine = None


def set_inference_engine(engine):
    """Called by main.py during app startup to inject the engine."""
    global _engine
    _engine = engine


def get_engine():
    if _engine is None:
        raise HTTPException(
            status_code=503,
            detail={"code": "MODEL_UNAVAILABLE", "message": "Inference service not ready"},
        )
    return _engine


@router.post("/image", response_model=DetectionResponse)
async def detect_image(
    file: UploadFile = File(...),
    user: User | None = Depends(get_optional_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload a single image and receive a deepfake detection verdict.

    Accepts: JPEG, PNG, WebP, BMP (max 20MB)
    Returns: verdict, score, confidence, heatmap, FFT map
    """
    engine = get_engine()

    # Validate file type
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "UNSUPPORTED_FORMAT",
                "message": f"File type '{file.content_type}' not supported. "
                           f"Accepted: JPEG, PNG, WebP, BMP",
            },
        )

    # Read and validate size
    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_IMAGE_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "FILE_TOO_LARGE",
                "message": f"File size {size_mb:.1f}MB exceeds limit of {MAX_IMAGE_SIZE_MB}MB",
            },
        )

    # Save uploaded file
    file_id = str(uuid.uuid4())
    file_ext = os.path.splitext(file.filename or "image.jpg")[1] or ".jpg"
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}{file_ext}")
    with open(file_path, "wb") as f:
        f.write(contents)

    # Create analysis record
    analysis = Analysis(
        user_id=user.id if user else None,
        type="image",
        status="processing",
        file_path=file_path,
        file_size_bytes=len(contents),
        file_mime_type=file.content_type,
    )
    db.add(analysis)
    await db.commit()
    await db.refresh(analysis)

    # Run inference
    try:
        import io
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        result = engine.analyse_image(image)

        # Save heatmap
        heatmap_url = None
        if result.get("heatmap") is not None:
            heatmap_path = os.path.join(HEATMAP_DIR, f"{file_id}.png")
            Image.fromarray(result["heatmap"]).save(heatmap_path)
            heatmap_url = f"/static/heatmaps/{file_id}.png"

        # Save FFT map
        fft_url = None
        if result.get("fft_anomaly") is not None:
            fft_path = os.path.join(FFT_DIR, f"{file_id}.png")
            Image.fromarray(result["fft_anomaly"]).save(fft_path)
            fft_url = f"/static/fft/{file_id}.png"

        # Update analysis record
        analysis.status = "done"
        analysis.overall_verdict = result["verdict"]
        analysis.overall_score = result["score"]
        analysis.processing_ms = result["latency_ms"]
        analysis.completed_at = datetime.now(timezone.utc)

        # Create detection result
        det_result = DetectionResult(
            analysis_id=analysis.id,
            score=result["score"],
            verdict=result["verdict"],
            face_detected=result["face_detected"],
            heatmap_path=heatmap_url,
            fft_map_path=fft_url,
        )
        db.add(det_result)
        await db.commit()

        return DetectionResponse(
            analysis_id=analysis.id,
            verdict=result["verdict"],
            score=result["score"],
            confidence=result["confidence"],
            face_detected=result["face_detected"],
            heatmap_url=heatmap_url,
            fft_url=fft_url,
            latency_ms=result["latency_ms"],
        )

    except Exception as e:
        analysis.status = "failed"
        analysis.error_message = str(e)
        await db.commit()
        raise HTTPException(
            status_code=500,
            detail={"code": "INTERNAL_ERROR", "message": f"Inference failed: {str(e)}"},
        )
