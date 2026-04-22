"""
FrequencyCNN — Enhanced FFT-domain feature extractor for DeepTrace.

This 5-layer convolutional network (with padded convolutions) processes
the 2D FFT log-magnitude map of a face crop.  It learns to detect the
periodic spectral artefacts that generative models leave in the
frequency domain.

Architecture (v1.1 — matches trained weights):
    Input:  1 x 256 x 256  (single-channel FFT magnitude map)
    Block1: Conv(1->32, k=3, p=1) + BN + ReLU
            Conv(32->32, k=3, p=1) + BN + ReLU + MaxPool(2)
    Block2: Conv(32->64, k=3, p=1) + BN + ReLU
            Conv(64->64, k=3, p=1) + BN + ReLU + MaxPool(2)
    Block3: Conv(64->128, k=3, p=1) + BN + ReLU
            Conv(128->128, k=3, p=1) + BN + ReLU + MaxPool(2)
    Block4: Conv(128->128, k=3, p=1) + BN + ReLU
    AdaptiveAvgPool(1) -> Dropout(0.2) -> Flatten
    Output: 128-dimensional frequency feature vector
"""

import torch
import torch.nn as nn


class FrequencyCNN(nn.Module):
    """
    Enhanced 5-layer CNN that operates on the FFT magnitude map to
    detect spectral fingerprints left by generative AI models.

    Parameters
    ----------
    out_features : int
        Dimensionality of the output feature vector. Default 128.
    """

    def __init__(self, out_features: int = 128) -> None:
        super().__init__()
        self.out_features = out_features

        # ── Block 1 — low-frequency pattern detection ───────────────
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # ── Block 2 — spectral peak detection ──────────────────────
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # ── Block 3 — checkerboard artefact detection ──────────────
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # ── Block 4 — high-frequency fingerprint ──────────────────
        self.block4 = nn.Sequential(
            nn.Conv2d(128, out_features, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_features),
            nn.ReLU(inplace=True),
        )

        # Global pooling + regularisation
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.2)

    # -----------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            FFT magnitude map tensor of shape (B, 1, 256, 256).

        Returns
        -------
        torch.Tensor
            Feature vector of shape (B, out_features).
        """
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x)           # (B, out_features, 1, 1)
        x = self.dropout(x)
        x = torch.flatten(x, start_dim=1)  # (B, out_features)
        return x
