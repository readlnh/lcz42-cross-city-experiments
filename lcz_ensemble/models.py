"""Native-resolution DenseNet201 used for the nine-channel family."""

from __future__ import annotations

import torch.nn as nn


def build_densenet201_native32(in_channels: int = 18, num_classes: int = 17) -> nn.Module:
    """Build a DenseNet201 tailored for native 32x32 patches and arbitrary input channels.

    Standard DenseNet201 uses a 7x7 conv (stride=2) and 3x3 maxpool (stride=2),
    reducing 32x32 input to 8x8 immediately and destroying spatial context.
    This constructor:
    1. Replaces conv0 with a 3x3 conv (stride=1, padding=1) with in_channels.
    2. Replaces pool0 with nn.Identity() to preserve spatial dimensions.
    3. Replaces the classifier with a linear head mapping 1920 features to num_classes.
    4. Initializes weights from scratch with Kaiming Normal (no ImageNet RGB transfer).
    """
    import torchvision.models as tvm

    model = tvm.densenet201(weights=None, num_classes=num_classes)
    model.features.conv0 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.features.pool0 = nn.Identity()
    nn.init.kaiming_normal_(model.features.conv0.weight, mode="fan_out", nonlinearity="relu")
    nn.init.kaiming_normal_(model.classifier.weight, mode="fan_out", nonlinearity="linear")
    nn.init.constant_(model.classifier.bias, 0.0)
    return model
