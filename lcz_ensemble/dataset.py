"""HDF5 layout and label conversion for the final nine-channel models."""

from __future__ import annotations

import h5py
import numpy as np


def labels_to_class(labels: np.ndarray) -> np.ndarray:
    """Convert LCZ42 labels to 0-based class ids.

    LCZ42 labels may appear as one-hot arrays, and MATLAB code converts them
    with `max(label)`. PyTorch's CrossEntropyLoss expects integer class ids, so
    this helper normalizes the possible label formats in one place.
    """

    labels = np.asarray(labels)
    if labels.ndim == 1:
        y = labels.astype(np.int64)
        if y.size == 0:
            raise ValueError("Empty LCZ label vector")
        if y.min() >= 1 and y.max() <= 17:
            y = y - 1
        elif y.min() < 0 or y.max() >= 17:
            raise ValueError("LCZ label vector must use 0..16 or 1..17")
        return y
    if 17 in labels.shape:
        axis = 0 if labels.shape[0] == 17 else 1
        return labels.argmax(axis=axis).astype(np.int64)
    raise ValueError(f"Cannot infer LCZ label shape: {labels.shape}")

def infer_num_samples(dataset: h5py.Dataset) -> int:
    """Infer the sample dimension for LCZ42 image arrays.

    Different tooling exposes HDF5 dimensions differently. In Python, LCZ42 is
    often seen as `[N,H,W,C]`, while MATLAB's `h5read` effectively led the
    original scripts to index arrays as `[C,H,W,N]`. This project accepts both
    layouts to make reproduction less brittle.
    """

    return int(dataset.shape[infer_sample_axis(dataset)])

def infer_sample_axis(dataset: h5py.Dataset) -> int:
    """Distinguish supported N-last and N-first LCZ image layouts by shape."""
    shape = dataset.shape
    if len(shape) != 4:
        raise ValueError(f"Expected 4D image dataset, got shape {shape}")
    if shape[1] != shape[2]:
        raise ValueError(f"Expected equal LCZ spatial dimensions, got shape {shape}")
    first_is_channel = shape[0] <= 32 and shape[-1] > 32
    last_is_channel = shape[-1] <= 32 and shape[0] > 32
    if first_is_channel:
        return 3
    if last_is_channel:
        return 0
    raise ValueError(f"Cannot distinguish sample/channel axes for LCZ image shape {shape}")

def _sample_to_chw(arr: np.ndarray, expected_channels: int) -> np.ndarray:
    """Return one sample in PyTorch channel-first format `[C,H,W]`."""

    arr = np.asarray(arr)
    if arr.ndim != 3:
        raise ValueError(f"Expected one 3D sample, got shape {arr.shape}")
    if arr.shape[0] == expected_channels:
        return arr
    if arr.shape[-1] == expected_channels:
        return np.transpose(arr, (2, 0, 1))
    # Fallback for future variants: choose the smallest channel-like dimension.
    # Core S1/S2 paths pass an exact expected channel count and should not rely on
    # this heuristic; it mainly preserves compatibility with historical experts.
    channel_axis = int(np.argmin(arr.shape))
    return np.moveaxis(arr, channel_axis, 0)
