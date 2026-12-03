"""Input channel specifications for the ten final DINO multichannel members."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NineBandInputSpec:
    channels: tuple[int, ...]
    s1_indices: tuple[int, ...]
    s2_indices: tuple[int, ...]
    anchor_s2_indices: tuple[int, ...]
    extra_s2_indices: tuple[int, ...]


def input_spec(channels: tuple[int, ...] | list[int]) -> NineBandInputSpec:
    """Use the three shortest-wavelength selected S2 bands as RGB-slot anchors."""
    mask = tuple(int(channel) for channel in channels)
    s1 = tuple(channel for channel in mask if 0 <= channel < 8)
    s2 = tuple(channel - 8 for channel in mask if 8 <= channel < 18)
    if (len(mask) != 9 or len(set(mask)) != 9 or len(s1) != 3
            or len(s2) != 6 or len(set(s2)) != 6 or any(channel not in range(18) for channel in mask)):
        raise ValueError("Expected three S1 and six S2 channels in one unique nine-band mask")
    anchors = tuple(reversed(sorted(s2)[:3]))
    extra = tuple(channel for channel in s2 if channel not in anchors)
    return NineBandInputSpec(mask, s1, s2, anchors, extra)


def member_spec(inputs: dict, member_id: str) -> NineBandInputSpec:
    if inputs.get("official_validation_used") or inputs.get("official_test_used"):
        raise ValueError("Member inputs must not use official holdout labels")
    rows = inputs["members"]
    ids = [row["id"] for row in rows]
    if len(rows) != 10 or len(set(ids)) != 10:
        raise ValueError("Expected ten unique final DINO members")
    specs = [input_spec(row["channels"]) for row in rows]
    if len({spec.channels for spec in specs}) != 10:
        raise ValueError("Final DINO member masks must be unique")
    if member_id not in ids:
        raise ValueError("Unknown final DINO member ID")
    return specs[ids.index(member_id)]
