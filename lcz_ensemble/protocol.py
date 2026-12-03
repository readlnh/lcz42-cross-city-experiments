"""Run content identities and the preserved City-Dev row partition."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream a potentially large artifact into a reproducible SHA-256 digest."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()

def canonical_json_sha256(payload: dict[str, Any]) -> str:
    """Hash JSON by content rather than by whitespace or dictionary insertion order."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

def _iter_datasets(group: h5py.Group, prefix: str = "") -> Iterable[tuple[str, h5py.Dataset]]:
    """Yield every nested HDF5 dataset with an absolute-like dataset path."""
    for name, item in group.items():
        path = f"{prefix}/{name}"
        if isinstance(item, h5py.Dataset):
            yield path, item
        else:
            yield from _iter_datasets(item, path)

def _sample_axis(shape: tuple[int, ...], num_samples: int) -> int | None:
    """Identify a unique axis aligned with the known number of training samples."""
    matches = [axis for axis, size in enumerate(shape) if size == num_samples]
    return matches[0] if len(matches) == 1 else None

def _decode_scalar(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace").strip()
    if isinstance(value, np.generic):
        return str(value.item())
    return str(value)

def _aligned_values(dataset: h5py.Dataset, num_samples: int) -> np.ndarray:
    """Convert a sample-aligned metadata dataset into one stable string per row."""
    axis = _sample_axis(dataset.shape, num_samples)
    if axis is None:
        raise ValueError(
            f"Dataset {dataset.name} with shape {dataset.shape} has no unique sample axis matching {num_samples}"
        )
    values = np.asarray(dataset[()])
    values = np.moveaxis(values, axis, 0)
    if values.ndim == 1:
        return np.asarray([_decode_scalar(value) for value in values], dtype=str)
    flattened = values.reshape(num_samples, -1)
    if flattened.shape[1] == 1:
        return np.asarray([_decode_scalar(value[0]) for value in flattened], dtype=str)
    return np.asarray(["|".join(_decode_scalar(part) for part in row) for row in flattened], dtype=str)

def find_city_dataset(
    geo_file: h5py.File, num_samples: int, requested_key: str | None = None
) -> tuple[str, np.ndarray]:
    """Resolve the city grouping field, preferring an explicit audited key.

    Automatic discovery is intentionally conservative. A merely sample-aligned
    numeric field must not silently become the domain label; ambiguous files
    require ``--city-key`` and human inspection.
    """
    if requested_key:
        key = requested_key if requested_key.startswith("/") else f"/{requested_key}"
        if key not in geo_file:
            raise KeyError(f"Requested city key {key!r} is absent from {geo_file.filename}")
        return key, _aligned_values(geo_file[key], num_samples)

    candidates: list[tuple[int, str, h5py.Dataset]] = []
    for path, dataset in _iter_datasets(geo_file):
        if _sample_axis(dataset.shape, num_samples) is None:
            continue
        lower = path.lower()
        score = 0
        if "city" in lower:
            score += 10
        if "domain" in lower or "scene" in lower or "location" in lower:
            score += 2
        if dataset.dtype.kind in {"S", "U", "O", "i", "u"}:
            score += 1
        candidates.append((score, path, dataset))

    if not candidates:
        raise ValueError("No sample-aligned city candidate was found in training_geo.h5")
    candidates.sort(key=lambda item: (-item[0], item[1]))
    best_score, best_path, best_dataset = candidates[0]
    if best_score < 10:
        choices = ", ".join(path for _, path, _ in candidates[:10])
        raise ValueError(
            "Could not identify a city dataset confidently. Pass --city-key explicitly. "
            f"Sample-aligned candidates: {choices}"
        )
    return best_path, _aligned_values(best_dataset, num_samples)

def load_split_artifact(path: str | Path) -> dict[str, Any]:
    """Read row subsets, validating their ranges, uniqueness, and separation."""
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    payload.pop("split_sha256", None)
    computed_hash = canonical_json_sha256(payload)
    payload["split_sha256"] = computed_hash

    if not isinstance(payload.get("splits"), dict) or not payload["splits"]:
        raise ValueError("Split artifact must contain row subsets")
    seen: set[int] = set()
    count = payload.get("num_samples", sum(len(rows) for rows in payload["splits"].values()))
    for name, rows in payload["splits"].items():
        indices = np.asarray(rows)
        if indices.ndim != 1 or (indices.size and not np.issubdtype(indices.dtype, np.integer)):
            raise ValueError(f"Invalid split row IDs: {name}")
        ids = set(indices.tolist())
        if len(ids) != len(indices) or ids & seen or any(index < 0 or index >= count for index in ids):
            raise ValueError(f"Split rows overlap, repeat, or are out of range: {name}")
        seen.update(ids)
    return payload
