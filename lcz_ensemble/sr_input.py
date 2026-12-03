"""Reflect LCZ42 optical patches to the context used by frozen SR preprocessing."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def _reflect_to_128(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4 or x.shape[1:] != (10, 32, 32):
        raise ValueError(f"Expected [B,10,32,32], got {tuple(x.shape)}")
    # PyTorch reflection padding cannot be wider than the current input.
    # Two 24-pixel pads place the original 32-pixel patch at [48:80,48:80].
    return F.pad(F.pad(x, (24, 24, 24, 24), mode="reflect"),
                 (24, 24, 24, 24), mode="reflect")
