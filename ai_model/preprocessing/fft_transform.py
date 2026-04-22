"""
FFT Transform — 2D FFT preprocessing pipeline for DeepTrace.

Converts an RGB face crop into a single-channel FFT log-magnitude map
suitable for the FrequencyCNN branch.

Pipeline (per AI Instructions §Step 4):
    1. Convert RGB → grayscale: L = 0.299R + 0.587G + 0.114B
    2. Compute 2D FFT:  F = numpy.fft.fft2(L)
    3. Shift DC to centre: F_s = numpy.fft.fftshift(F)
    4. Log-magnitude:  M = log(|F_s| + 1)
    5. Normalise to [0, 1]:  M_n = (M - min) / (max - min + ε)
    6. Convert to float32 tensor of shape (1, 256, 256)
"""

import numpy as np
import torch
from PIL import Image


class FFTTransform:
    """
    Callable transform that converts a PIL Image or numpy array
    into a normalised FFT magnitude map tensor.

    Parameters
    ----------
    target_size : tuple[int, int]
        Output spatial dimensions. Default (256, 256).
    epsilon : float
        Small constant to prevent division by zero. Default 1e-8.
    """

    def __init__(
        self,
        target_size: tuple[int, int] = (256, 256),
        epsilon: float = 1e-8,
    ) -> None:
        self.target_size = target_size
        self.epsilon = epsilon

    # -----------------------------------------------------------------
    def __call__(self, image) -> torch.Tensor:
        """
        Parameters
        ----------
        image : PIL.Image.Image | numpy.ndarray
            RGB image (any size).

        Returns
        -------
        torch.Tensor
            FFT magnitude map of shape (1, H, W), normalised to [0, 1].
        """
        # Ensure numpy array
        if isinstance(image, Image.Image):
            image = np.array(image.resize(self.target_size))
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(image).resize(self.target_size)
            image = np.array(pil_image)

        # Step 1 — Convert to grayscale
        if image.ndim == 3:
            gray = (
                0.299 * image[:, :, 0].astype(np.float64)
                + 0.587 * image[:, :, 1].astype(np.float64)
                + 0.114 * image[:, :, 2].astype(np.float64)
            )
        else:
            gray = image.astype(np.float64)

        # Step 2 & 3 — 2D FFT + shift DC to centre
        f_transform = np.fft.fft2(gray)
        f_shifted = np.fft.fftshift(f_transform)

        # Step 4 — Log-magnitude
        magnitude = np.log(np.abs(f_shifted) + 1.0)

        # Step 5 — Normalise to [0, 1]
        m_min = magnitude.min()
        m_max = magnitude.max()
        magnitude_norm = (magnitude - m_min) / (m_max - m_min + self.epsilon)

        # Step 6 — Convert to tensor (1, H, W)
        tensor = torch.from_numpy(magnitude_norm).float().unsqueeze(0)
        return tensor

    # -----------------------------------------------------------------
    @staticmethod
    def get_anomaly_mask(
        fft_magnitude: np.ndarray,
        threshold_sigma: float = 2.5,
    ) -> np.ndarray:
        """
        Generate a binary anomaly mask by thresholding at
        mean + threshold_sigma * std.

        Used for FFT anomaly highlighting in the UI
        (per AI Instructions §Step 8).

        Parameters
        ----------
        fft_magnitude : numpy.ndarray
            Normalised FFT magnitude map.
        threshold_sigma : float
            Number of standard deviations above mean.

        Returns
        -------
        numpy.ndarray
            Boolean mask where True indicates anomalous frequencies.
        """
        mean_val = fft_magnitude.mean()
        std_val = fft_magnitude.std()
        return fft_magnitude > (mean_val + threshold_sigma * std_val)
