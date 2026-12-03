"""Contracts shared by the selected nine-channel full-training stages."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lcz_ensemble.nine_channel import validate_candidate
from lcz_ensemble.protocol import load_split_artifact, sha256_file
from lcz_ensemble.records import read_record
from lcz_ensemble.validation import validate_normalization, validate_training_data


def _load_release_freeze(root: Path, data_dir: str | Path, freeze: dict) -> dict:
    if (
        freeze.get("release_schema") != "lcz42-public-densenet-freeze-v1"
        or freeze.get("official_validation_loaded") is not False
        or freeze.get("official_test_loaded") is not False
        or (freeze.get("official_test_authorized_after_training") is not True)
    ):
        raise ValueError("Invalid public DenseNet run manifest")
    selection_path = root / "members.json"

    selection = read_record(selection_path, "selection_sha256")
    members = selection["selected_models"]
    if (
        selection["official_validation_used"]
        or selection["official_test_used"]
        or len({row["candidate"]["id"] for row in members}) != 10
        or len(members) != 10
        or members != freeze["members"]
    ):
        raise ValueError("Public DenseNet selection differs")
    for row in members:
        validate_candidate(row["candidate"])
        if not 1 <= row["epoch"] <= 30:
            raise ValueError("Invalid selected epoch")
    split_path = root / "training_rows.json"
    split = load_split_artifact(split_path)
    indices = np.asarray(split["splits"]["train"], dtype=np.int64)
    if set(split["splits"]) != {"train"} or not np.array_equal(indices, np.arange(352366)):
        raise ValueError("Public DenseNet full-data rows changed")
    validate_training_data(data_dir)
    validate_normalization(root / "normalization.json")
    if (sha256_file(Path(data_dir) / "training.h5") != freeze["input_hashes"]["training.h5"]
            or sha256_file(root / "normalization.json") != freeze["normalization_sha256"]
            or split["split_sha256"] != freeze["full_split_sha256"]
            or sha256_file(selection_path) != freeze["selection_file_sha256"]):
        raise ValueError("Run recipe or input contents changed; prepare a new run manifest")

    return freeze


def load_final_freeze(root: str | Path, data_dir: str | Path) -> dict:
    root = Path(root)
    freeze = read_record(root / "run.json", "freeze_sha256")
    if freeze.get("release_schema") != "lcz42-public-densenet-freeze-v1":
        raise ValueError(
            "Create a local run manifest "
            "with lcz-ensemble train --family densenet; see docs/REPRODUCE.md."
        )
    return _load_release_freeze(root, data_dir, freeze)
