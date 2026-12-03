"""Data, model, cache, and resume checks for the two ensemble pipelines."""

from __future__ import annotations

import json
import subprocess
import warnings
from pathlib import Path

import h5py
import numpy as np

from lcz_ensemble.dataset import _sample_to_chw, infer_num_samples, labels_to_class
from lcz_ensemble.protocol import sha256_file

METADATA_KEYS = {
    "commit",
    "git_commit",
    "gpu",
    "source_hashes",
    "source_sha256",
    "source_file_stats",
    "pipeline_sha256",
    "sr_source_sha256",
    "source_path",
    "source_size",
    "source_mtime_ns",
    "cache_mtime_ns",
    "sr_training_cache_mtime_ns",
    "elapsed_seconds",
}


def portable_identity(value):
    """Keep content and recipe identity while ignoring location and source metadata."""
    if isinstance(value, dict):
        return {
            key: portable_identity(item)
            for key, item in value.items()
            if key not in METADATA_KEYS and not key.endswith("_mtime_ns")
        }
    if isinstance(value, list):
        return [portable_identity(item) for item in value]
    return value


def require_same_run(recorded: dict, current: dict) -> None:
    expected = portable_identity(recorded)
    observed = portable_identity(current)
    if expected != observed:
        raise ValueError("Run/resume configuration or input content differs")


def validate_training_data(data_dir: str | Path, *, rows: int = 352366) -> None:
    """Check sensor dimensions and labels without opening official holdouts."""
    with h5py.File(Path(data_dir) / "training.h5", "r") as handle:
        for name, channels in (("sen1", 8), ("sen2", 10)):
            data = handle[name]
            if infer_num_samples(data) != rows:
                raise ValueError(f"Unexpected training {name} row count")
            raw = data[0] if data.shape[0] == rows else data[..., 0]
            sample = _sample_to_chw(np.asarray(raw), channels)
            if sample.shape != (channels, 32, 32) or not np.isfinite(sample).all():
                raise ValueError(f"Invalid training {name} shape or values")
        labels = labels_to_class(handle["label"][()])
        if labels.shape != (rows,) or not np.isin(labels, np.arange(17)).all():
            raise ValueError("Invalid training labels or row count")


def validate_normalization(path: str | Path) -> dict:
    stats = json.loads(Path(path).read_text())
    if stats.get("normalization_source") != "v2_train_only" or stats.get("train_samples") != 274400:
        raise ValueError("Expected City-Dev-train-only normalization")
    for sensor, channels in (("sen1", 8), ("sen2", 10)):
        item = stats["channel_statistics"][sensor]
        mean, std = np.asarray(item["mean"]), np.asarray(item["std"])
        if (
            mean.shape != (channels,)
            or std.shape != (channels,)
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or (std <= 0).any()
        ):
            raise ValueError(f"Invalid {sensor} normalization")
    return stats


def validate_sr_cache(path: str | Path, manifest: dict, source: str | Path, *, rows: int = 352366) -> None:
    expected_scope = "training.h5_only" if rows == 352366 else "unlabeled_testing.h5_only"
    if (
        manifest.get("scope") != expected_scope
        or manifest.get("complete") is not True
        or manifest.get("completed_rows") != rows
        or manifest.get("output_shape") != [rows, 64, 64, 10]
    ):
        raise ValueError("Incomplete or incompatible SR cache manifest")
    with h5py.File(path, "r") as handle:
        if handle["sr_sen2"].shape != (rows, 64, 64, 10) or handle["sr_sen2"].dtype != np.float16:
            raise ValueError("Invalid SR cache shape or dtype")
        if int(handle.attrs.get("completed_rows", 0)) != rows:
            raise ValueError("Incomplete SR cache rows")
    # New caches bind to input contents, so moving/copying files is harmless.
    if manifest.get("source_h5_sha256") and sha256_file(source) != manifest["source_h5_sha256"]:
        raise ValueError("SR cache was built from different input content")
    if not manifest.get("source_h5_sha256"):
        warnings.warn(
            "Legacy SR cache has no input content fingerprint; rebuild it for content-bound validation.",
            RuntimeWarning,
            stacklevel=2,
        )


def sr_weight_identity(weights_root: str | Path) -> dict:
    """Identify the supplied SR weights to avoid mixing preprocessing runs."""
    from lcz_ensemble.sen2sr_lite_loader import WEIGHT_FILES

    return {name: sha256_file(Path(weights_root) / name) for name in WEIGHT_FILES}


def validate_dino_selection(freeze: dict, selection: dict) -> None:
    members = freeze["members"]
    epochs = freeze["selected_epochs"]
    candidates = {row["id"]: row["best_epoch"] for row in selection["members"]}
    if (
        len(members) != 10
        or len(set(members)) != 10
        or set(epochs) != set(members)
        or members != selection["winner"]["members"]
        or any(
            not isinstance(epochs[m], int) or not 1 <= epochs[m] <= 6 or epochs[m] != candidates.get(m) for m in members
        )
        or freeze["architecture"] != "facebook/dinov3-vitl16-pretrain-sat493m"
        or freeze["fusion"] != "equal_mean_of_17_class_softmax"
        or freeze["official_validation_used"]
        or freeze["official_test_used"]
        or selection["official_validation_loaded"]
        or selection["official_test_loaded"]
    ):
        raise ValueError("Invalid or inconsistent DINO selection recipe")


def validate_dino_model(model_dir: str | Path) -> None:
    config = json.loads((Path(model_dir) / "config.json").read_text())
    expected = {"model_type": "dinov3_vit", "hidden_size": 1024, "num_hidden_layers": 24, "patch_size": 16}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected a DINOv3 ViT-L/16 model configuration")
    if not (Path(model_dir) / "model.safetensors").is_file():
        raise FileNotFoundError("Missing pretrained model.safetensors")


def git_revision(root: str | Path) -> str | None:
    """Record a revision when available; source ZIPs need no Git checkout."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
