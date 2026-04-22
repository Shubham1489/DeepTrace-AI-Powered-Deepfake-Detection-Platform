"""
EfficientNetBranch — Spatial (RGB) feature extractor for DeepTrace.

Uses EfficientNet-B0 pretrained on ImageNet-1K as the backbone.
The final classification head is removed; the 1280-dimensional
global-average-pooled feature vector is used as the spatial
representation.

Freezing strategy (per AI Documentation §2):
    Blocks 1-4:  frozen during fine-tuning (retain ImageNet features)
    Blocks 5-7:  trainable (adapt to deepfake-specific features)
    FC head:     trainable (part of DualStreamNet classifier)
"""

import torch
import torch.nn as nn
from torchvision import models


class EfficientNetBranch(nn.Module):
    """
    EfficientNet-B0 backbone that outputs a 1280-dim spatial feature vector.

    Parameters
    ----------
    pretrained : bool
        Whether to load ImageNet-1K pretrained weights.
    freeze_blocks : int
        Number of initial MBConv blocks to freeze (default 4).
    """

    FEATURE_DIM = 1280  # EfficientNet-B0 GAP output dimensionality

    def __init__(
        self,
        pretrained: bool = True,
        freeze_blocks: int = 4,
    ) -> None:
        super().__init__()

        # Load EfficientNet-B0 with or without pretrained weights
        if pretrained:
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
            self.backbone = models.efficientnet_b0(weights=weights)
        else:
            self.backbone = models.efficientnet_b0(weights=None)

        # Remove the original classifier head — we only want features
        self.backbone.classifier = nn.Identity()

        # ── Freeze early blocks ─────────────────────────────────────
        self._freeze_early_blocks(freeze_blocks)

    # -----------------------------------------------------------------
    def _freeze_early_blocks(self, n_blocks: int) -> None:
        """Freeze the first `n_blocks` MBConv blocks + stem."""
        # Freeze stem (initial conv + bn)
        for param in self.backbone.features[0].parameters():
            param.requires_grad = False

        # Freeze MBConv blocks 1..n_blocks
        for i in range(1, min(n_blocks + 1, len(self.backbone.features))):
            for param in self.backbone.features[i].parameters():
                param.requires_grad = False

    # -----------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            RGB image tensor of shape (B, 3, 256, 256), normalised
            with ImageNet mean/std.

        Returns
        -------
        torch.Tensor
            Spatial feature vector of shape (B, 1280).
        """
        return self.backbone(x)

    # -----------------------------------------------------------------
    def get_last_conv_layer(self) -> nn.Module:
        """Return the final convolutional layer for Grad-CAM."""
        return self.backbone.features[-1]
