"""Nine-channel input adapter for the final DINO multichannel members."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from lcz_ensemble.dinov3_input_spec import NineBandInputSpec
from lcz_ensemble.dinov3_preprocessing import RGB_S2_INDICES, SAT_MEAN, SAT_STD, prepare_sat_rgb


def prepare_multichannel_input(
    sen1_z: torch.Tensor,
    sen2_z: torch.Tensor,
    s2_mean: torch.Tensor,
    s2_std: torch.Tensor,
    spec: NineBandInputSpec,
    *,
    image_size: int = 128,
) -> torch.Tensor:
    """Prepare anchor optics plus the six remaining train-standardized bands.

    Anchor optics use the same reflectance reconstruction, resize and SAT
    channel normalization as SAT-493M optical preprocessing. The three shortest-
    wavelength selected S2 bands populate the red, green and blue adapter
    slots in descending wavelength order. The exact original RGB routine is
    called for masks containing all B04/B03/B02 bands.
    """
    if sen1_z.ndim != 4 or sen1_z.shape[1:] != (8, 32, 32):
        raise ValueError("Expected [N,8,32,32] S1 patches")
    if sen2_z.ndim != 4 or sen2_z.shape[1:] != (10, 32, 32):
        raise ValueError("Expected [N,10,32,32] S2 patches")
    if sen1_z.shape[0] != sen2_z.shape[0]:
        raise ValueError("S1 and S2 batch sizes differ")
    if image_size < 32 or image_size % 16:
        raise ValueError("Image size must be at least 32 and divisible by 16")
    if s2_mean.numel() != 10 or s2_std.numel() != 10 or (s2_std <= 0).any():
        raise ValueError("Expected ten valid train-only S2 normalization statistics")
    if spec.anchor_s2_indices == RGB_S2_INDICES:
        optical = prepare_sat_rgb(sen2_z, s2_mean, s2_std, image_size=image_size)
    else:
        raw = sen2_z * s2_std.reshape(1, 10, 1, 1) + s2_mean.reshape(1, 10, 1, 1)
        optical = F.interpolate(raw[:, spec.anchor_s2_indices],
                                size=(image_size, image_size), mode="bilinear",
                                align_corners=False, antialias=True)
        sat_mean = optical.new_tensor(SAT_MEAN).reshape(1, 3, 1, 1)
        sat_std = optical.new_tensor(SAT_STD).reshape(1, 3, 1, 1)
        optical = (optical - sat_mean) / sat_std
    extra = torch.cat((sen1_z[:, spec.s1_indices],
                       sen2_z[:, spec.extra_s2_indices]), dim=1)
    extra = F.interpolate(extra, size=(image_size, image_size), mode="bilinear",
                          align_corners=False, antialias=True)
    nine = torch.cat((optical, extra), dim=1)
    if nine.shape[1] != 9 or not torch.isfinite(nine).all():
        raise ValueError("Invalid nine-band DINO input")
    return nine


class DINOv3MultichannelClassifier(nn.Module):
    """Full-backbone DINOv3 with learned 9-to-3 adapter and 17-class head."""

    def __init__(self, backbone: nn.Module, hidden_size: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(hidden_size, 17)
        self.adapter = nn.Conv2d(9, 3, kernel_size=1, bias=False)
        with torch.no_grad():
            self.adapter.weight.zero_()
            for channel in range(3):
                self.adapter.weight[channel, channel, 0, 0] = 1.0
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(True)

    def adapt_input(self, nine_channels: torch.Tensor) -> torch.Tensor:
        if nine_channels.ndim != 4 or nine_channels.shape[1] != 9:
            raise ValueError("Expected nine input channels")
        with torch.autocast(device_type=nine_channels.device.type, enabled=False):
            return self.adapter(nine_channels.float())

    def forward(self, nine_channels: torch.Tensor) -> torch.Tensor:
        output = self.backbone(pixel_values=self.adapt_input(nine_channels))
        pooled = getattr(output, "pooler_output", None)
        if pooled is None:
            pooled = output.last_hidden_state[:, 0]
        return self.classifier(pooled)
