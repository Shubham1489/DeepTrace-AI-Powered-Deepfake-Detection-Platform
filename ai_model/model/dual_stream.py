"""
DualStreamNet — DeepTrace Core Architecture (Enhanced v1.1).

Two-branch CNN that processes each input through parallel feature
extraction streams and fuses the learned representations for binary
classification (REAL vs FAKE).

Architecture:
    Branch A (Spatial):   EfficientNet-B0  → 1280-dim vector
    Branch B (Frequency): FrequencyCNN     → 128-dim  vector
    Concatenation:        [1280 + 128]     = 1408-dim tensor
    FC(1408 → 512) + BN + ReLU + Dropout(0.5)
    FC(512  → 256) + ReLU + Dropout(0.3)
    FC(256  → 1)
    Sigmoid                               → score ∈ [0, 1]

Total parameters: ~5.7 million
Model size on disk: ~22 MB (float32)
"""

import torch
import torch.nn as nn

from .efficientnet_branch import EfficientNetBranch
from .frequency_cnn import FrequencyCNN


class DualStreamNet(nn.Module):
    """
    Dual-stream CNN combining spatial (RGB) and frequency (FFT) analysis
    for deepfake detection.

    Parameters
    ----------
    pretrained : bool
        Whether to load ImageNet-pretrained EfficientNet-B0 weights.
    freeze_blocks : int
        Number of early EfficientNet blocks to freeze (default 4).
    freq_features : int
        Output dimensionality of the FrequencyCNN branch (default 128).
    dropout : float
        Primary dropout probability in the classifier head (default 0.5).
    """

    def __init__(
        self,
        pretrained: bool = True,
        freeze_blocks: int = 4,
        freq_features: int = 128,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        # ── Branch A — RGB Spatial Stream ───────────────────────────
        self.rgb_branch = EfficientNetBranch(
            pretrained=pretrained,
            freeze_blocks=freeze_blocks,
        )

        # ── Branch B — FFT Frequency Stream ─────────────────────────
        self.freq_branch = FrequencyCNN(out_features=freq_features)

        # ── Enhanced Classifier Head ────────────────────────────────
        fused_dim = EfficientNetBranch.FEATURE_DIM + freq_features  # 1408
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, 1),
        )

        # Sigmoid applied separately so we can access raw logits
        self.sigmoid = nn.Sigmoid()

        # Initialise classifier weights for stable training
        self._init_classifier()

    # -----------------------------------------------------------------
    def _init_classifier(self) -> None:
        """Kaiming initialisation for classifier layers."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    # -----------------------------------------------------------------
    def forward(
        self,
        rgb: torch.Tensor,
        fft: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        rgb : torch.Tensor
            RGB image tensor of shape (B, 3, 256, 256).
        fft : torch.Tensor
            FFT magnitude map tensor of shape (B, 1, 256, 256).

        Returns
        -------
        torch.Tensor
            Sigmoid probability score of shape (B, 1), where values
            closer to 1.0 indicate higher likelihood of being
            AI-generated (FAKE).
        """
        f_rgb = self.rgb_branch(rgb)      # (B, 1280)
        f_freq = self.freq_branch(fft)    # (B, 128)

        # Feature-level fusion via concatenation
        f_combined = torch.cat([f_rgb, f_freq], dim=1)  # (B, 1408)

        logits = self.classifier(f_combined)  # (B, 1)
        score = self.sigmoid(logits)          # (B, 1)
        return score

    # -----------------------------------------------------------------
    def forward_logits(
        self,
        rgb: torch.Tensor,
        fft: torch.Tensor,
    ) -> torch.Tensor:
        """Return raw logits (pre-sigmoid) for BCEWithLogitsLoss."""
        f_rgb = self.rgb_branch(rgb)
        f_freq = self.freq_branch(fft)
        f_combined = torch.cat([f_rgb, f_freq], dim=1)
        return self.classifier(f_combined)

    # -----------------------------------------------------------------
    def get_features(
        self,
        rgb: torch.Tensor,
        fft: torch.Tensor,
    ) -> torch.Tensor:
        """Return the 1408-dim fused feature vector (for t-SNE etc.)."""
        f_rgb = self.rgb_branch(rgb)
        f_freq = self.freq_branch(fft)
        return torch.cat([f_rgb, f_freq], dim=1)

    # -----------------------------------------------------------------
    def get_grad_cam_layer(self) -> nn.Module:
        """Return the EfficientNet last conv layer for Grad-CAM."""
        return self.rgb_branch.get_last_conv_layer()
