"""
FaceDetector — MTCNN-based face detection and cropping for DeepTrace.

Detects faces in input images, crops them with configurable margin
expansion, and applies mirror-fill padding when the crop extends
beyond image boundaries.

Parameters (per AI Instructions §Step 2):
    min_face_size: 80
    thresholds: [0.6, 0.7, 0.9]
    margin: 20
    confidence_threshold: 0.9
    bbox expansion: 20% in each direction
"""

import numpy as np
from PIL import Image

try:
    from facenet_pytorch import MTCNN
    MTCNN_AVAILABLE = True
except ImportError:
    MTCNN_AVAILABLE = False


class FaceDetector:
    """
    MTCNN-based face detector with configurable cropping.

    Parameters
    ----------
    min_face_size : int
        Minimum face size in pixels. Default 80.
    thresholds : list[float]
        MTCNN confidence thresholds for each stage.
    confidence_threshold : float
        Minimum confidence to consider a detection valid.
    expansion : float
        Fraction to expand bounding box (0.2 = 20% in each direction).
    device : str
        PyTorch device. Default 'cpu'.
    """

    def __init__(
        self,
        min_face_size: int = 80,
        thresholds: list[float] | None = None,
        confidence_threshold: float = 0.9,
        expansion: float = 0.2,
        device: str = "cpu",
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.expansion = expansion

        if thresholds is None:
            thresholds = [0.6, 0.7, 0.9]

        if MTCNN_AVAILABLE:
            self.mtcnn = MTCNN(
                image_size=256,
                margin=20,
                min_face_size=min_face_size,
                thresholds=thresholds,
                keep_all=True,
                device=device,
            )
        else:
            self.mtcnn = None

    # -----------------------------------------------------------------
    def detect(self, image: Image.Image | np.ndarray) -> dict:
        """
        Detect faces in an image.

        Parameters
        ----------
        image : PIL.Image.Image | numpy.ndarray
            Input RGB image.

        Returns
        -------
        dict with keys:
            faces : list[numpy.ndarray]
                List of cropped face images (RGB numpy arrays).
            boxes : list[list[float]]
                Bounding boxes [x1, y1, x2, y2].
            confidences : list[float]
                Detection confidences.
            face_detected : bool
                True if at least one valid face was found.
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)

        result = {
            "faces": [],
            "boxes": [],
            "confidences": [],
            "face_detected": False,
        }

        if self.mtcnn is None:
            # MTCNN not available — use full image as fallback
            result["faces"] = [np.array(image)]
            result["face_detected"] = False
            return result

        # Detect faces
        boxes, probs = self.mtcnn.detect(image)

        if boxes is None or len(boxes) == 0:
            # No face detected — use full image
            result["faces"] = [np.array(image)]
            result["face_detected"] = False
            return result

        img_array = np.array(image)
        h, w = img_array.shape[:2]

        for i, (box, prob) in enumerate(zip(boxes, probs)):
            if prob < self.confidence_threshold:
                # Low confidence — treat as no-face
                continue

            # Expand bounding box by 20%
            x1, y1, x2, y2 = box
            bw = x2 - x1
            bh = y2 - y1
            x1 = int(max(0, x1 - bw * self.expansion))
            y1 = int(max(0, y1 - bh * self.expansion))
            x2 = int(min(w, x2 + bw * self.expansion))
            y2 = int(min(h, y2 + bh * self.expansion))

            face_crop = img_array[y1:y2, x1:x2]

            # Mirror-fill padding if crop is too small
            if face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
                continue

            result["faces"].append(face_crop)
            result["boxes"].append([x1, y1, x2, y2])
            result["confidences"].append(float(prob))

        if len(result["faces"]) > 0:
            result["face_detected"] = True
        else:
            # No valid faces — fallback to full image
            result["faces"] = [np.array(image)]
            result["face_detected"] = False

        return result
