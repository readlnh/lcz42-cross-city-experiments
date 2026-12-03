"""Original SAR and cached SR optical inputs for the final DenseNet members."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch

from lcz_ensemble.dataset import _sample_to_chw
from lcz_ensemble.paired import PairedLCZ42Dataset


class SRDataset(PairedLCZ42Dataset):
    """Read original S1 plus cached SR S2, preserving full-training row IDs."""

    def __init__(self, data_dir: str | Path, split_artifact: str | Path,
                 subset: str, statistics: str | Path, cache_h5: str | Path,
                 branch: str) -> None:
        if branch != "sr":
            raise ValueError(f"Expected SR preprocessing, got: {branch}")
        super().__init__(data_dir, split_artifact, subset, statistics)
        self.branch = branch
        self.cache_h5 = Path(cache_h5)
        self._cache: h5py.File | None = None
        if branch == "sr":
            with h5py.File(self.cache_h5, "r") as handle:
                if (handle["sr_sen2"].shape != (self._num_samples, 64, 64, 10)
                        or int(handle.attrs["completed_rows"]) != self._num_samples):
                    raise ValueError("SR cache is incomplete or has the wrong dimensions")
                identity = json.loads(handle.attrs["identity_json"])
                if identity["scope"] != "training.h5_only":
                    raise ValueError("SR cache was not built only from training.h5")

    def _open_cache(self) -> h5py.File:
        if self._cache is None:
            self._cache = h5py.File(self.cache_h5, "r")
        return self._cache

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[item])
        first = self._read("sen1", index, 8)
        if self.branch == "sr":
            raw = self._open_cache()["sr_sen2"][index]
            second = torch.from_numpy(_sample_to_chw(np.asarray(raw), 10).astype(np.float32))
            second = (second - self._means["sen2"]) / self._stds["sen2"]
        return {"sen1": first, "sen2": second,
                "label": torch.tensor(int(self._labels[index]), dtype=torch.long),
                "index": torch.tensor(index, dtype=torch.long)}

    def __getstate__(self) -> dict[str, object]:
        state = super().__getstate__()
        state["_cache"] = None
        return state

    def __del__(self) -> None:
        cache = getattr(self, "_cache", None)
        if cache is not None:
            cache.close()
        super().__del__()
