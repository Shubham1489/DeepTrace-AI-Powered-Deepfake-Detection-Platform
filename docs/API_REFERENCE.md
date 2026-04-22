# 📡 DeepTrace API Reference

> Complete API documentation for the DeepTrace FastAPI backend.

**Base URL:** `http://localhost:8000`  
**API Prefix:** `/api/v1`  
**Interactive Docs:** [http://localhost:8000/docs](http://localhost:8000/docs) (Swagger UI)  
**ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## Table of Contents

- [Authentication](#authentication)
- [Detection](#detection)
- [History](#history)
- [Health](#health)
- [Error Handling](#error-handling)
- [Rate Limiting](#rate-limiting)

---

## Authentication

All authenticated endpoints require a Bearer token in the `Authorization` header:

```
Authorization: Bearer <access_token>
```

### POST `/api/v1/auth/register`

Create a new user account.

**Request Body:**
```json
{
  "email": "user@example.com",
  "password": "SecurePass123",
  "full_name": "Shubham Swain"
}
```

**Validation Rules:**
- `email` — Valid email format (RFC 5322)
- `password` — Minimum 8 characters
- `full_name` — 1–120 characters

**Response (201):**
```json
{
  "id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "email": "user@example.com",
  "full_name": "Shubham Swain",
  "tier": "free",
  "email_verified": false,
  "created_at": "2026-04-21T12:00:00Z"
}
```

**Errors:**
| Status | Code | Description |
|--------|------|-------------|
| 400 | `EMAIL_EXISTS` | Email already registered |
| 422 | Validation | Invalid email/password format |

---

### POST `/api/v1/auth/login`

Authenticate and receive JWT tokens.

**Request Body:**
```json
{
  "email": "user@example.com",
  "password": "SecurePass123"
}
```

**Response (200):**
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "refresh_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer"
}
```

**Token Details:**
| Token | TTL | Usage |
|-------|-----|-------|
| `access_token` | 15 minutes | API request authentication |
| `refresh_token` | 7 days | Obtain new access token |

**Errors:**
| Status | Code | Description |
|--------|------|-------------|
| 401 | `INVALID_CREDENTIALS` | Wrong email or password |

---

### POST `/api/v1/auth/refresh`

Refresh an expired access token.

**Request Body:**
```json
{
  "refresh_token": "eyJhbGciOiJIUzI1NiIs..."
}
```

**Response (200):**
```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "refresh_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer"
}
```

---

### GET `/api/v1/auth/me`

Get current authenticated user profile.

**Headers:** `Authorization: Bearer <access_token>`

**Response (200):**
```json
{
  "id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "email": "user@example.com",
  "full_name": "Shubham Swain",
  "tier": "free",
  "email_verified": false,
  "created_at": "2026-04-21T12:00:00Z"
}
```

---

## Detection

### POST `/api/v1/detect/image`

Upload an image for deepfake detection analysis.

**Authentication:** Optional (anonymous analysis allowed with rate limits)

**Request:**
- Content-Type: `multipart/form-data`
- Field: `file` — Image file

**Supported Formats:**
| Format | MIME Type |
|--------|----------|
| JPEG | `image/jpeg` |
| PNG | `image/png` |
| WebP | `image/webp` |
| BMP | `image/bmp` |

**Size Limit:** 20 MB

**Response (200):**
```json
{
  "success": true,
  "analysis_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "verdict": "FAKE",
  "score": 0.8723,
  "confidence": 0.7446,
  "face_detected": true,
  "heatmap_url": "/static/heatmaps/a1b2c3d4.png",
  "fft_url": "/static/fft/a1b2c3d4.png",
  "latency_ms": 1523
}
```

**Response Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `success` | boolean | Always `true` for successful responses |
| `analysis_id` | string | Unique analysis identifier (UUID) |
| `verdict` | string | `REAL`, `FAKE`, or `INCONCLUSIVE` |
| `score` | float | Raw sigmoid output [0.0, 1.0]. Higher = more likely fake |
| `confidence` | float | `|score - 0.5| × 2` — certainty of the verdict [0.0, 1.0] |
| `face_detected` | boolean | Whether a face was found by MTCNN |
| `heatmap_url` | string? | URL to Grad-CAM heatmap overlay image |
| `fft_url` | string? | URL to FFT anomaly map image |
| `latency_ms` | integer | Processing time in milliseconds |

**Verdict Thresholds:**

| Score Range | Verdict | Meaning |
|-------------|---------|---------|
| `< 0.45` | `REAL` | Likely authentic content |
| `0.45 – 0.55` | `INCONCLUSIVE` | Insufficient evidence |
| `> 0.55` | `FAKE` | AI-generated content detected |

**Errors:**
| Status | Code | Description |
|--------|------|-------------|
| 400 | `UNSUPPORTED_FORMAT` | Invalid file type |
| 400 | `FILE_TOO_LARGE` | Exceeds 20MB limit |
| 503 | `MODEL_UNAVAILABLE` | AI model not loaded |
| 500 | `INTERNAL_ERROR` | Inference failed |

**cURL Example:**
```bash
curl -X POST http://localhost:8000/api/v1/detect/image \
  -H "Authorization: Bearer <token>" \
  -F "file=@photo.jpg"
```

**Python Example:**
```python
import requests

url = "http://localhost:8000/api/v1/detect/image"
headers = {"Authorization": "Bearer YOUR_TOKEN"}
files = {"file": open("photo.jpg", "rb")}

response = requests.post(url, headers=headers, files=files)
result = response.json()

print(f"Verdict: {result['verdict']}")
print(f"Score: {result['score']}")
print(f"Confidence: {result['confidence']}")
```

---

## History

### GET `/api/v1/history`

List all past analyses for the authenticated user.

**Headers:** `Authorization: Bearer <access_token>`

**Query Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `skip` | int | 0 | Pagination offset |
| `limit` | int | 50 | Max results (1–100) |
| `type` | string | — | Filter: `image` or `video` |

**Response (200):**
```json
[
  {
    "id": "analysis-uuid-1",
    "type": "image",
    "status": "done",
    "overall_verdict": "FAKE",
    "overall_score": 0.87,
    "processing_ms": 1523,
    "created_at": "2026-04-21T12:00:00Z",
    "completed_at": "2026-04-21T12:00:02Z"
  }
]
```

---

### GET `/api/v1/history/{analysis_id}`

Get detailed results for a specific analysis.

**Headers:** `Authorization: Bearer <access_token>`

**Response (200):**
```json
{
  "analysis": {
    "id": "analysis-uuid-1",
    "type": "image",
    "status": "done",
    "overall_verdict": "FAKE",
    "overall_score": 0.87,
    "processing_ms": 1523,
    "created_at": "2026-04-21T12:00:00Z",
    "completed_at": "2026-04-21T12:00:02Z"
  },
  "results": [
    {
      "id": "result-uuid-1",
      "frame_index": null,
      "score": 0.87,
      "verdict": "FAKE",
      "face_detected": true,
      "heatmap_path": "/static/heatmaps/abc.png",
      "fft_map_path": "/static/fft/abc.png"
    }
  ]
}
```

**Errors:**
| Status | Code | Description |
|--------|------|-------------|
| 404 | `NOT_FOUND` | Analysis not found |
| 403 | `FORBIDDEN` | Not owned by user |

---

## Health

### GET `/api/v1/health`

Check API health and model status.

**Authentication:** None required

**Response (200):**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "model_loaded": true,
  "device": "cpu"
}
```

### GET `/`

Root endpoint with API info.

**Response (200):**
```json
{
  "name": "DeepTrace API",
  "version": "1.0.0",
  "docs": "/docs",
  "health": "/api/v1/health"
}
```

---

## Error Handling

All errors follow a consistent format:

```json
{
  "success": false,
  "error": {
    "code": "ERROR_CODE",
    "message": "Human-readable description"
  }
}
```

### Standard Error Codes

| HTTP Status | Code | Description |
|-------------|------|-------------|
| 400 | `UNSUPPORTED_FORMAT` | Invalid file type uploaded |
| 400 | `FILE_TOO_LARGE` | File exceeds size limit |
| 400 | `EMAIL_EXISTS` | Email already registered |
| 401 | `INVALID_CREDENTIALS` | Wrong email/password |
| 401 | `TOKEN_EXPIRED` | JWT token has expired |
| 401 | `INVALID_TOKEN` | Malformed or tampered token |
| 403 | `FORBIDDEN` | Insufficient permissions |
| 404 | `NOT_FOUND` | Resource not found |
| 429 | `RATE_LIMITED` | Too many requests |
| 500 | `INTERNAL_ERROR` | Unexpected server error |
| 503 | `MODEL_UNAVAILABLE` | AI model not loaded |

---

## Rate Limiting

Requests are rate-limited per user tier:

| Tier | Limit | Description |
|------|-------|-------------|
| **Anonymous** | 10/hour | No authentication required |
| **Free** | 100/hour | Registered user (default) |
| **Pro** | 10,000/hour | Upgraded subscription |

Rate limit headers included in responses:
```
X-RateLimit-Limit: 100
X-RateLimit-Remaining: 95
X-RateLimit-Reset: 1714250400
```

---

## Static Assets

Generated assets are served from `/static/`:

| Path | Description |
|------|-------------|
| `/static/heatmaps/{id}.png` | Grad-CAM heatmap overlay |
| `/static/fft/{id}.png` | FFT anomaly map |

---

*DeepTrace API v1.0 — April 2026*
