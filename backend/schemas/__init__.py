"""Pydantic schemas for request/response validation."""

from datetime import datetime
from pydantic import BaseModel, EmailStr, Field


# ── Auth Schemas ─────────────────────────────────────────────────────

class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, description="Min 8 chars, 1 uppercase, 1 number")
    full_name: str = Field(min_length=1, max_length=120)


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserResponse(BaseModel):
    id: str
    email: str
    full_name: str
    tier: str
    email_verified: bool
    created_at: datetime

    class Config:
        from_attributes = True


class UserUpdate(BaseModel):
    full_name: str | None = None
    avatar_url: str | None = None


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class TokenData(BaseModel):
    user_id: str | None = None
    email: str | None = None
    tier: str | None = None


# ── Analysis Schemas ─────────────────────────────────────────────────

class AnalysisResponse(BaseModel):
    id: str
    type: str
    status: str
    overall_verdict: str | None = None
    overall_score: float | None = None
    processing_ms: int | None = None
    created_at: datetime
    completed_at: datetime | None = None

    class Config:
        from_attributes = True


class DetectionResponse(BaseModel):
    success: bool = True
    analysis_id: str
    verdict: str
    score: float
    confidence: float
    face_detected: bool
    heatmap_url: str | None = None
    fft_url: str | None = None
    latency_ms: int


class DetectionResultResponse(BaseModel):
    id: str
    frame_index: int | None = None
    score: float
    verdict: str
    face_detected: bool
    heatmap_path: str | None = None
    fft_map_path: str | None = None

    class Config:
        from_attributes = True


# ── Error Schema ─────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    success: bool = False
    error: dict = Field(default_factory=lambda: {
        "code": "INTERNAL_ERROR",
        "message": "An unexpected error occurred"
    })


# ── Health Schema ────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "1.0.0"
    model_loaded: bool = False
    device: str = "cpu"
