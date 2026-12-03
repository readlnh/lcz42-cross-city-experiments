"""Paired Sentinel-1/Sentinel-2 inputs and synchronized geometry for final models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from lcz_ensemble.dataset import _sample_to_chw, infer_num_samples, infer_sample_axis, labels_to_class
from lcz_ensemble.protocol import load_split_artifact

ProtocolSubset = Literal["train", "dev"]


def load_channel_statistics(path: str | Path) -> dict[str, dict[str, list[float]]]:
    """Load and validate internal-train-only per-channel normalization values."""
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    stats = payload.get("channel_statistics", payload)
    for modality, channels in (("sen1", 8), ("sen2", 10)):
        if modality not in stats:
            raise KeyError(f"Missing {modality} statistics in {path}")
        if len(stats[modality]["mean"]) != channels or len(stats[modality]["std"]) != channels:
            raise ValueError(f"Expected {channels} channel statistics for {modality}")
    return stats


class PairedLCZ42Dataset(Dataset):
    """Read full-band paired S1/S2 samples from one frozen protocol subset.

    HDF5 handles are opened lazily per process. This matters for multi-worker
    DataLoaders because sharing a live h5py handle across forked workers can cause
    corrupted reads or deadlocks on network filesystems.
    """

    def __init__(
        self,
        data_dir: str | Path,
        split_artifact: str | Path,
        subset: ProtocolSubset,
        statistics: str | Path | dict[str, dict[str, list[float]]],
    ) -> None:
        self.data_dir = Path(data_dir)
        self.training_path = self.data_dir / "training.h5"
        if not self.training_path.exists():
            raise FileNotFoundError(self.training_path)
        artifact = load_split_artifact(split_artifact)
        if subset not in artifact["splits"]:
            raise KeyError(f"Unknown protocol subset {subset!r}")
        self.subset = subset
        # Dataset item numbers are local positions; these values are original HDF5
        # row IDs. Preserve that distinction when joining predictions across runs.
        self.indices = np.asarray(artifact["splits"][subset], dtype=np.int64)
        self.split_sha256 = artifact["split_sha256"]
        self.statistics = load_channel_statistics(statistics) if isinstance(statistics, (str, Path)) else statistics
        self._h5: h5py.File | None = None

        with h5py.File(self.training_path, "r") as handle:
            self._num_samples = infer_num_samples(handle["sen2"])
            if infer_num_samples(handle["sen1"]) != self._num_samples:
                raise ValueError("S1 and S2 sample counts differ")
            self._labels = labels_to_class(handle["label"][()])
        if len(self._labels) != self._num_samples:
            raise ValueError("Image/label sample counts differ")
        if len(self.indices) and (self.indices.min() < 0 or self.indices.max() >= self._num_samples):
            raise IndexError("Split artifact contains out-of-range sample indices")

        self._means = {
            key: torch.tensor(value["mean"], dtype=torch.float32)[:, None, None]
            for key, value in self.statistics.items()
            if key in {"sen1", "sen2"}
        }
        self._stds = {
            key: torch.tensor(value["std"], dtype=torch.float32)[:, None, None]
            for key, value in self.statistics.items()
            if key in {"sen1", "sen2"}
        }

    def __len__(self) -> int:
        return len(self.indices)

    def _open(self) -> h5py.File:
        """Open the training HDF5 once inside the current worker process."""
        if self._h5 is None:
            self._h5 = h5py.File(self.training_path, "r")
        return self._h5

    def _read(self, key: str, index: int, channels: int) -> torch.Tensor:
        """Read one original row, convert it to CHW, and normalize by train stats."""
        dataset = self._open()[key]
        array = dataset[index] if infer_sample_axis(dataset) == 0 else dataset[..., index]
        chw = _sample_to_chw(np.asarray(array), channels).astype(np.float32)
        tensor = torch.from_numpy(chw)
        # Both sensors use their own per-channel statistics, fitted on internal
        # train only. Reusing them for dev/heldout avoids distribution-dependent
        # preprocessing and does not mix SAR values with optical reflectances.
        return (tensor - self._means[key]) / self._stds[key]

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        return {
            "sen1": self._read("sen1", index, 8),
            "sen2": self._read("sen2", index, 10),
            "label": torch.tensor(int(self._labels[index]), dtype=torch.long),
            "index": torch.tensor(index, dtype=torch.long),
        }

    @property
    def labels(self) -> np.ndarray:
        return self._labels[self.indices]

    def __getstate__(self) -> dict[str, object]:
        """Drop process-local HDF5 state when DataLoader serializes the dataset."""
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def __del__(self) -> None:
        handle = getattr(self, "_h5", None)
        if handle is not None:
            handle.close()


def apply_synchronized_geometry(
    sen1: torch.Tensor,
    sen2: torch.Tensor,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one sampled dihedral transform to both modalities of each current pair.

    Sampling is per sample, not per batch. S1 and S2 nevertheless use identical
    decisions for that sample so corresponding coordinates remain corresponding.
    """

    if sen1.shape[0] != sen2.shape[0] or sen1.shape[-2:] != sen2.shape[-2:]:
        raise ValueError(f"Cannot synchronize geometry for {sen1.shape=} and {sen2.shape=}")
    batch_size = sen1.shape[0]
    # Draw per pair, not per channel or per sensor: independent sensor transforms
    # would make spatially corresponding S1/S2 patches describe different positions.
    horizontal = torch.rand(batch_size, generator=generator) < 0.5
    vertical = torch.rand(batch_size, generator=generator) < 0.5
    rotations = torch.randint(0, 4, (batch_size,), generator=generator)
    out1 = []
    out2 = []
    for index in range(batch_size):
        first = sen1[index]
        second = sen2[index]
        if bool(horizontal[index]):
            first = torch.flip(first, dims=(-1,))
            second = torch.flip(second, dims=(-1,))
        if bool(vertical[index]):
            first = torch.flip(first, dims=(-2,))
            second = torch.flip(second, dims=(-2,))
        k = int(rotations[index])
        first = torch.rot90(first, k=k, dims=(-2, -1))
        second = torch.rot90(second, k=k, dims=(-2, -1))
        out1.append(first)
        out2.append(second)
    return torch.stack(out1), torch.stack(out2)
