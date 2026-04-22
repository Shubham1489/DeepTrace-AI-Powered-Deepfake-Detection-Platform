"""
InferenceEngine — High-level inference interface for DeepTrace.

Handles model loading, preprocessing, inference, and output
formatting. This is the main entry point for all detection
requests from both the API and the Streamlit app.

Verdict thresholds (per AI Instructions §Step 6 / Business Logic §1.3):
    score < 0.45  → REAL
    0.45 ≤ score ≤ 0.55 → INCONCLUSIVE
    score > 0.55  → FAKE
"""

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from ..model.dual_stream import DualStreamNet
from ..preprocessing.fft_transform import FFTTransform
from ..preprocessing.face_detector import FaceDetector
from ..preprocessing.transforms import get_rgb_transforms
from .gradcam import GradCAM


# ── Verdict constants ────────────────────────────────────────────────
VERDICT_REAL = "REAL"
VERDICT_FAKE = "FAKE"
VERDICT_INCONCLUSIVE = "INCONCLUSIVE"

THRESHOLD_REAL = 0.45
THRESHOLD_FAKE = 0.55


class InferenceEngine:
    """
    DeepTrace inference engine.

    Loads the DualStreamNet model, preprocesses inputs, runs inference,
    and returns structured results with verdicts, confidence scores,
    heatmaps, and FFT maps.

    Parameters
    ----------
    weights_path : str | Path | None
        Path to the .pth model weights file.
    device : str
        PyTorch device ('cpu' or 'cuda').
    """

    def __init__(
        self,
        weights_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        # Auto-detect device
        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        # Initialise model
        self.model = DualStreamNet(pretrained=True)

        if weights_path and os.path.exists(weights_path):
            state_dict = torch.load(
                weights_path, map_location=self.device, weights_only=True
            )
            self.model.load_state_dict(state_dict)
            print(f"[OK] Loaded model weights from {weights_path}")
        else:
            print("[WARN] No weights loaded - using pretrained EfficientNet + random FreqCNN")

        self.model.to(self.device)
        self.model.eval()

        # Preprocessors
        self.rgb_transform = get_rgb_transforms(training=False)
        self.fft_transform = FFTTransform(target_size=(256, 256))
        self.face_detector = FaceDetector(device=str(self.device))

        # Grad-CAM
        self.gradcam = GradCAM(self.model)

    # -----------------------------------------------------------------
    def analyse_image(
        self,
        image: Image.Image | np.ndarray,
        generate_heatmap: bool = True,
        generate_fft_map: bool = True,
    ) -> dict[str, Any]:
        """
        Analyse a single image for deepfake detection.

        Parameters
        ----------
        image : PIL.Image | numpy.ndarray
            Input RGB image.
        generate_heatmap : bool
            Whether to generate a Grad-CAM heatmap overlay.
        generate_fft_map : bool
            Whether to generate the FFT anomaly map.

        Returns
        -------
        dict with keys:
            verdict : str — REAL | FAKE | INCONCLUSIVE
            score : float — raw sigmoid score [0, 1]
            confidence : float — confidence in verdict [0, 1]
            face_detected : bool
            face_bbox : list | None
            heatmap : numpy.ndarray | None — overlay image
            fft_map : numpy.ndarray | None — FFT magnitude map
            fft_anomaly : numpy.ndarray | None — anomaly highlighted map
            latency_ms : int
        """
        start_time = time.time()

        # Ensure PIL Image
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        image = image.convert("RGB")

        # Face detection
        detection = self.face_detector.detect(image)
        face_img = detection["faces"][0]  # Use first face
        face_detected = detection["face_detected"]
        face_bbox = detection["boxes"][0] if detection["boxes"] else None

        # Convert face crop to PIL for transforms
        if isinstance(face_img, np.ndarray):
            face_pil = Image.fromarray(face_img)
        else:
            face_pil = face_img

        # Preprocessing
        rgb_tensor = self.rgb_transform(face_pil).unsqueeze(0).to(self.device)
        fft_tensor = self.fft_transform(face_pil).unsqueeze(0).to(self.device)

        # Inference
        with torch.no_grad():
            score = self.model(rgb_tensor, fft_tensor)
        score_value = score.item()

        # Verdict determination
        verdict = self._determine_verdict(score_value)
        confidence = self._calculate_confidence(score_value)

        # Heatmap generation
        heatmap = None
        if generate_heatmap:
            try:
                original_array = np.array(face_pil.resize((256, 256)))
                heatmap = self.gradcam.generate_overlay(
                    rgb_tensor, fft_tensor, original_array
                )
            except Exception:
                pass

        # FFT map generation
        fft_map = None
        fft_anomaly = None
        if generate_fft_map:
            fft_array = self.fft_transform(face_pil).squeeze(0).numpy()
            fft_map = (fft_array * 255).astype(np.uint8)

            # Anomaly highlighting
            anomaly_mask = FFTTransform.get_anomaly_mask(fft_array)
            fft_anomaly = self._create_fft_anomaly_image(fft_array, anomaly_mask)

        latency_ms = int((time.time() - start_time) * 1000)

        return {
            "verdict": verdict,
            "score": round(score_value, 4),
            "confidence": round(confidence, 4),
            "face_detected": face_detected,
            "face_bbox": face_bbox,
            "heatmap": heatmap,
            "fft_map": fft_map,
            "fft_anomaly": fft_anomaly,
            "latency_ms": latency_ms,
        }

    # -----------------------------------------------------------------
    def analyse_video_frame(
        self, frame: np.ndarray
    ) -> dict[str, Any]:
        """
        Analyse a single video frame (lightweight — no heatmap).

        Returns dict with verdict, score, confidence, face_detected.
        """
        result = self.analyse_image(
            frame, generate_heatmap=False, generate_fft_map=False
        )
        return {
            "verdict": result["verdict"],
            "score": result["score"],
            "confidence": result["confidence"],
            "face_detected": result["face_detected"],
        }

    # -----------------------------------------------------------------
    @staticmethod
    def _determine_verdict(score: float) -> str:
        if score < THRESHOLD_REAL:
            return VERDICT_REAL
        elif score > THRESHOLD_FAKE:
            return VERDICT_FAKE
        else:
            return VERDICT_INCONCLUSIVE

    @staticmethod
    def _calculate_confidence(score: float) -> float:
        """
        Confidence formula:
        |score − 0.5| × 2 → maps to 0 at boundary, 1 at extremes.
        """
        return round(abs(score - 0.5) * 2, 4)

    @staticmethod
    def _create_fft_anomaly_image(
        fft_magnitude: np.ndarray,
        anomaly_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Create an FFT anomaly image with red highlighting.

        Normal frequencies shown in grayscale, anomalous in red.
        """
        # Grayscale base
        gray = (fft_magnitude * 255).astype(np.uint8)
        rgb = np.stack([gray, gray, gray], axis=-1)

        # Highlight anomalies in red
        rgb[anomaly_mask, 0] = 255
        rgb[anomaly_mask, 1] = 50
        rgb[anomaly_mask, 2] = 50

        return rgb
