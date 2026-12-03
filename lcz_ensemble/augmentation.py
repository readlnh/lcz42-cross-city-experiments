"""Same-source paired cat-and-crop and conservative S2 gain perturbation."""

from __future__ import annotations

import torch

from lcz_ensemble.paired import apply_synchronized_geometry

POLICIES = ("geometry", "cat", "cat_no_rotation", "spectral", "cat_spectral")

# Tensor convention throughout this module: first=[B,8,H,W] (S1),
# second=[B,10,H,W] (S2). Inputs are already standardized using training-only
# statistics. Spatial operations commute with per-channel standardization;
# multiplicative intensity changes do not, so spectral gain is handled below.


def cat_crop_pair(first, second, generator, probability=0.5, rotate=True):
    """Use the same four rotations and crop coordinates for every S1/S2 pair.

    Views are sampled with replacement, following Algorithm 2 of Wang (2026).
    Output stays at native resolution. No other sample or label is consumed.
    """
    if first.shape[-2:] != second.shape[-2:] or first.shape[-1] != first.shape[-2]:
        raise ValueError("Expected matching square spatial dimensions")
    # Keep unselected samples unchanged and avoid mutating the caller's batch.
    # One probability draw selects an entire paired patch, not individual bands.
    a, b = first.clone(), second.clone()
    size = first.shape[-1]
    for i in range(first.shape[0]):
        if float(torch.rand((), generator=generator)) >= probability:
            continue
        # Each number is a count of 90-degree rotations. Sampling with replacement
        # permits repeated views; this is not a permutation of four unique angles.
        angles = torch.randint(0, 4, (4,), generator=generator).tolist()
        if not rotate:
            angles = [0] * 4
        # For a 2H-by-2H mosaic and H-by-H output, valid crop origins include H.
        # Draw once outside the sensor loop to retain S1/S2 spatial correspondence.
        x, y = torch.randint(0, size + 1, (2,), generator=generator).tolist()
        for source, target in ((first, a), (second, b)):
            views = [torch.rot90(source[i], k, (-2, -1)) for k in angles]
            # Concatenate columns along width, then rows along height. Channels
            # remain untouched, and all four tiles come from the same source patch.
            grid = torch.cat((torch.cat(views[:2], -1), torch.cat(views[2:], -1)), -2)
            target[i] = grid[:, y : y + size, x : x + size]
    return a, b


def augment_pair(first, second, policy, geometry_rng, policy_rng, means, stds):
    """Apply geometry first; optical gain acts in reflectance, not z-score space.

    A single positive gain per S2 patch preserves normalized-difference indices
    (apart from numerical epsilon) without asserting full physical realism.
    Independent RNG streams keep baseline geometry comparable across policies.
    """
    if policy not in POLICIES:
        raise ValueError(policy)
    # All five conditions include this baseline transform. In particular,
    # cat_no_rotation disables only the additional rotations inside the mosaic.
    first, second = apply_synchronized_geometry(first, second, geometry_rng)
    if policy in {"cat", "cat_no_rotation", "cat_spectral"}:
        first, second = cat_crop_pair(first, second, policy_rng, rotate=policy != "cat_no_rotation")
    if policy in {"spectral", "cat_spectral"}:
        # Broadcasting [B,1,1,1] gives each patch one common positive multiplier:
        # every optical band and pixel receives the same gain, unlike channel jitter.
        # Using this RNG for both cat and gain means policies share distributions,
        # not necessarily identical per-sample cat draws over a whole training run.
        gain = 0.9 + 0.2 * torch.rand((len(second), 1, 1, 1), generator=policy_rng)
        gain = gain.to(second.device)
        # If z=(x-mu)/sigma, the desired output is (g*x-mu)/sigma, not g*z.
        # A common g cancels in (g*a-g*b)/(g*a+g*b) wherever the denominator
        # is defined. Clipping or band-specific gains would break this property.
        raw = second * stds + means
        second = (raw * gain - means) / stds
    return first, second
