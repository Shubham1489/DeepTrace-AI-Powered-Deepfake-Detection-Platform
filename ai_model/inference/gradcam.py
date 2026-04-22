"""
Grad-CAM — Gradient-weighted Class Activation Mapping for DeepTrace.

Generates spatial heatmaps showing which image regions most influenced
the model's REAL/FAKE decision.

Algorithm (per AI Instructions §Step 7):
    1. Register forward hook on EfficientNet-B0's last MBConv output
    2. Register backward hook to capture gradients
    3. Run backward pass from output score
    4. Weight each feature map channel by its global average gradient
    5. Sum weighted maps → ReLU → normalise → resize to 256×256
    6. Apply "jet" colour map and blend with original image (α=0.5)
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class GradCAM:
    """
    Grad-CAM heatmap generator for the DualStreamNet spatial branch.

    Parameters
    ----------
    model : torch.nn.Module
        The DualStreamNet model.
    target_layer : torch.nn.Module | None
        The target convolutional layer. If None, uses the model's
        get_grad_cam_layer() method.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        target_layer: torch.nn.Module | None = None,
    ) -> None:
        self.model = model
        self.target_layer = target_layer or model.get_grad_cam_layer()

        self._activations = None
        self._gradients = None

        # Register hooks
        self._forward_hook = self.target_layer.register_forward_hook(
            self._save_activation
        )
        self._backward_hook = self.target_layer.register_full_backward_hook(
            self._save_gradient
        )

    # -----------------------------------------------------------------
    def _save_activation(self, module, input, output):
        self._activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    # -----------------------------------------------------------------
    def generate(
        self,
        rgb_tensor: torch.Tensor,
        fft_tensor: torch.Tensor,
        target_size: tuple[int, int] = (256, 256),
    ) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap.

        Parameters
        ----------
        rgb_tensor : torch.Tensor
            RGB input tensor of shape (1, 3, 256, 256).
        fft_tensor : torch.Tensor
            FFT input tensor of shape (1, 1, 256, 256).
        target_size : tuple
            Output heatmap size.

        Returns
        -------
        numpy.ndarray
            Heatmap of shape (H, W), normalised to [0, 1].
        """
        self.model.eval()

        # Enable gradients for this forward pass
        rgb_input = rgb_tensor.clone().requires_grad_(True)

        # Forward pass
        score = self.model(rgb_input, fft_tensor)

        # Backward pass from the score
        self.model.zero_grad()
        score.backward(retain_graph=True)

        if self._activations is None or self._gradients is None:
            # Fallback: return uniform heatmap
            return np.ones(target_size, dtype=np.float32) * 0.5

        # Global average pooling of gradients → channel weights
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted sum of feature maps
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)

        # ReLU — only keep positive contributions
        cam = F.relu(cam)

        # Resize to target size
        cam = F.interpolate(
            cam, size=target_size, mode="bilinear", align_corners=False
        )

        # Normalise to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    # -----------------------------------------------------------------
    def generate_overlay(
        self,
        rgb_tensor: torch.Tensor,
        fft_tensor: torch.Tensor,
        original_image: np.ndarray,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Generate a coloured Grad-CAM overlay on the original image.

        Parameters
        ----------
        rgb_tensor, fft_tensor : torch.Tensor
            Model inputs.
        original_image : numpy.ndarray
            Original RGB image array (H, W, 3), uint8.
        alpha : float
            Blending weight for the heatmap overlay.

        Returns
        -------
        numpy.ndarray
            Blended image (H, W, 3), uint8.
        """
        h, w = original_image.shape[:2]
        heatmap = self.generate(rgb_tensor, fft_tensor, target_size=(h, w))

        # Convert heatmap to colour using jet colourmap
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)

        if CV2_AVAILABLE:
            coloured = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            coloured = cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB)
        else:
            # Fallback — simple red channel mapping
            coloured = np.zeros((*heatmap.shape, 3), dtype=np.uint8)
            coloured[:, :, 0] = heatmap_uint8  # Red channel
            coloured[:, :, 2] = 255 - heatmap_uint8  # Blue channel

        # Blend
        blended = (
            alpha * coloured.astype(np.float32)
            + (1 - alpha) * original_image.astype(np.float32)
        ).clip(0, 255).astype(np.uint8)

        return blended

    # -----------------------------------------------------------------
    def cleanup(self) -> None:
        """Remove hooks to prevent memory leaks."""
        self._forward_hook.remove()
        self._backward_hook.remove()
