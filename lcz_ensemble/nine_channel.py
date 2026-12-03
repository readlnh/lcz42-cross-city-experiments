"""Fixed nine-channel masks for the selected DenseNet members."""

from __future__ import annotations

import torch

POLICIES = ("cat_no_rotation", "spectral", "cat_spectral", "sr")


def validate_candidate(candidate: dict) -> None:
    if candidate["policy"] not in POLICIES:
        raise ValueError("Unknown policy")
    channels = candidate["channels"]
    if (len(channels) != 9 or channels != sorted(set(channels))
            or any(not isinstance(channel, int) or not 0 <= channel < 18 for channel in channels)
            or sum(channel < 8 for channel in channels) != 3):
        raise ValueError("Expected three S1 and six S2 unique sorted zero-based channels")


def select_channels(sen1: torch.Tensor, sen2: torch.Tensor,
                    channels: list[int]) -> torch.Tensor:
    """Apply one fixed mask after synchronized full-band preprocessing."""
    validate_candidate({"policy": POLICIES[0], "channels": channels})
    if sen1.ndim != 4 or sen2.ndim != 4 or sen1.shape[1] != 8 or sen2.shape[1] != 10:
        raise ValueError("Expected BCHW tensors with 8 S1 and 10 S2 bands")
    if sen1.shape[0] != sen2.shape[0] or sen1.shape[-2:] != sen2.shape[-2:]:
        raise ValueError("Sensors must have matching batch and spatial dimensions")
    return torch.cat((sen1, sen2), dim=1)[:, channels]
