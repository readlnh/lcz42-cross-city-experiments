"""Shared deterministic data loading and checkpoint helpers for both families."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from lcz_ensemble.paired import PairedLCZ42Dataset


def make_loader(
    dataset: PairedLCZ42Dataset,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    drop_last: bool,
    seed: int,
    persistent_workers: bool | None = None,
) -> DataLoader:
    """Build a reproducible DataLoader with an explicit shuffle generator."""
    generator = torch.Generator().manual_seed(seed)

    def seed_worker(worker_id: int) -> None:
        # Worker-local NumPy/Torch seeds make future stochastic dataset code
        # deterministic without coupling it to the main-process RNG stream.
        worker_seed = (seed + worker_id) % (2**32)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0) if persistent_workers is None else persistent_workers,
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=seed_worker,
    )


def _save_checkpoint(payload: dict[str, Any], path: Path) -> None:
    """Atomically replace a checkpoint so preemption cannot leave a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _rng_state(loader: DataLoader | None = None) -> dict[str, Any]:
    """Capture all RNG streams that can affect batch order, masks, or augmentation."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    if loader is not None and loader.generator is not None:
        state["loader_generator"] = loader.generator.get_state()
    return state


def _restore_rng_state(state: dict[str, Any], loader: DataLoader | None = None) -> None:
    """Restore stochastic state before constructing the next resumed epoch."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    if loader is not None and loader.generator is not None and state.get("loader_generator") is not None:
        loader.generator.set_state(state["loader_generator"])
