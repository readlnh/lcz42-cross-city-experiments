"""SAT-493M RGB normalization shared by the final nine-channel DINO input."""

from __future__ import annotations

import torch
from torch.nn import functional as F

# Official SAT-493M RGB preprocessing, applied after reconstructing LCZ42
# Sentinel-2 reflectances from the frozen City-Dev train-only z-scores.
SAT_MEAN = (0.430, 0.411, 0.296)
SAT_STD = (0.213, 0.156, 0.143)
RGB_S2_INDICES = (2, 1, 0)  # LCZ42 B04, B03, B02.


def prepare_sat_rgb(
    sen2_z: torch.Tensor,
    s2_mean: torch.Tensor,
    s2_std: torch.Tensor,
    *,
    image_size: int = 128,
) -> torch.Tensor:
    """Map normalized ten-band S2 to SAT-pretraining-normalized RGB.

    Upsampling gives the patch-16 ViT more tokens; it does not add new spatial
    information to the original 32x32 Sentinel-2 patch.
    """
    if sen2_z.ndim != 4 or sen2_z.shape[1:] != (10, 32, 32):
        raise ValueError(f"Expected [N,10,32,32] S2 patches, got {tuple(sen2_z.shape)}")
    if image_size < 32 or image_size % 16:
        raise ValueError("DINOv3 image size must be at least 32 and divisible by 16")
    if s2_mean.numel() != 10 or s2_std.numel() != 10 or (s2_std <= 0).any():
        raise ValueError("Expected ten valid training-only S2 means and standard deviations")
    raw = sen2_z * s2_std.reshape(1, 10, 1, 1) + s2_mean.reshape(1, 10, 1, 1)
    rgb = raw[:, RGB_S2_INDICES]
    rgb = F.interpolate(rgb, size=(image_size, image_size), mode="bilinear",
                        align_corners=False, antialias=True)
    mean = rgb.new_tensor(SAT_MEAN).reshape(1, 3, 1, 1)
    std = rgb.new_tensor(SAT_STD).reshape(1, 3, 1, 1)
    result = (rgb - mean) / std
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite DINOv3 input")
    return result
