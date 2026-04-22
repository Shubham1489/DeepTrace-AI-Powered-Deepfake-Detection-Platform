"""
Standard image transforms for the DeepTrace RGB branch.

ImageNet normalisation values (per AI Documentation §2):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

Training augmentation (per AI Documentation §5):
    HorizontalFlip, ColorJitter, JPEG compression (q=50-95),
    GaussianNoise
"""

import numpy as np
from PIL import Image
import torch
from torchvision import transforms


# ── Standard transforms ──────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
INPUT_SIZE = 256


def get_rgb_transforms(training: bool = False) -> transforms.Compose:
    """
    Get RGB image transforms for the EfficientNet-B0 branch.

    Parameters
    ----------
    training : bool
        If True, include augmentation transforms.

    Returns
    -------
    torchvision.transforms.Compose
    """
    if training:
        return transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.1,
                hue=0.05,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


def get_fft_transforms() -> None:
    """FFT transforms are handled by FFTTransform class directly."""
    return None


class JPEGCompress:
    """
    Random JPEG compression augmentation.

    Parameters
    ----------
    quality_range : tuple[int, int]
        Range of JPEG quality factors.
    probability : float
        Probability of applying the transform.
    """

    def __init__(
        self,
        quality_range: tuple[int, int] = (50, 95),
        probability: float = 0.3,
    ) -> None:
        self.quality_range = quality_range
        self.probability = probability

    def __call__(self, image: Image.Image) -> Image.Image:
        if np.random.random() > self.probability:
            return image

        import io
        quality = np.random.randint(*self.quality_range)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


class GaussianNoise:
    """
    Add Gaussian noise to a tensor.

    Parameters
    ----------
    std : float
        Standard deviation of the noise.
    probability : float
        Probability of applying the noise.
    """

    def __init__(self, std: float = 0.01, probability: float = 0.2) -> None:
        self.std = std
        self.probability = probability

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if np.random.random() > self.probability:
            return tensor
        noise = torch.randn_like(tensor) * self.std
        return tensor + noise


def get_training_transforms_with_augmentation() -> transforms.Compose:
    """
    Full training transforms including JPEG compression and noise.
    """
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        JPEGCompress(quality_range=(50, 95), probability=0.3),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2,
            saturation=0.1, hue=0.05,
        ),
        transforms.ToTensor(),
        GaussianNoise(std=0.01, probability=0.2),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
