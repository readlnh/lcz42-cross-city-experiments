"""One fixed, complete recipe per final ensemble; derived files are run outputs."""

from __future__ import annotations

import json
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
FAMILIES = ("densenet", "dino_multichannel")
DINO_TRAINING = {
    "batch_size": 8, "num_workers": 4, "seed": 20261016, "accumulation": 8,
    "scheduler_horizon_epochs": 6, "backbone_lr": 1e-5, "head_adapter_lr": 1e-4,
    "weight_decay": 0.05, "image_size": 128, "amp": "bfloat16", "gradient_checkpointing": True,
}


def load_config(family: str, directory: Path = CONFIG_DIR) -> dict:
    if family not in FAMILIES:
        raise ValueError(f"Unknown ensemble family: {family}")
    config = json.loads((directory / f"{family}.json").read_text())
    members = config["members"]
    if (config["schema"] != "lcz42-final-ensemble-v1" or config["family"] != family
            or config["official_validation_used"] or config["official_test_used"]
            or config["fusion"] != "equal_mean_of_17_class_softmax"
            or config["full_training"]["num_samples"] != 352366
            or len(members) != 10 or len({m["id"] for m in members}) != 10):
        raise ValueError("Invalid final ensemble configuration")
    for member in members:
        channels = member["channels"]
        if (len(channels) != 9 or channels != sorted(set(channels))
                or any(type(c) is not int or c not in range(18) for c in channels)
                or sum(c < 8 for c in channels) != 3
                or type(member["epochs"]) is not int
                or not 1 <= member["epochs"] <= (30 if family == "densenet" else 6)):
            raise ValueError("Invalid final ensemble member")
    if family == "dino_multichannel" and config["training"] != DINO_TRAINING:
        raise ValueError("DINO training settings must match the published recipe")
    return config


def run_records(config: dict) -> dict[str, dict]:
    """Expand the fixed recipe into the record formats consumed by existing trainers."""
    members = config["members"]
    ids = [m["id"] for m in members]
    flags = {"official_validation_used": False, "official_test_used": False}
    records = {
        "ensemble.json": config,
        "normalization.json": config["normalization"],
        "training_rows.json": {**config["full_training"], "splits": {"train": list(range(352366))}},
    }
    metrics = config["recorded_citydev"]
    if config["family"] == "densenet":
        records["members.json"] = {
            **flags, "selected_ids": ids, **metrics,
            "selected_models": [
                {"candidate": {k: m[k] for k in ("id", "channels", "policy", "training_seed")}, "epoch": m["epochs"]}
                for m in members
            ],
        }
    else:
        records["members.json"] = {
            "members": [{"id": m["id"], "best_epoch": m["epochs"]} for m in members],
            "winner": {"members": ids, **metrics},
            "official_validation_loaded": False, "official_test_loaded": False,
        }
        records["recipe.json"] = {
            **flags, "architecture": config["architecture"], "members": ids,
            "selected_epochs": {m["id"]: m["epochs"] for m in members}, "fusion": config["fusion"],
            "citydev_accuracy": metrics["accuracy"], "citydev_macro_f1": metrics["macro_f1"],
        }
        records["inputs.json"] = {**flags, "members": [{"id": m["id"], "channels": m["channels"]} for m in members]}
    return records


def write_run_records(config: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    for name, value in run_records(config).items():
        (directory / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def check_run_records(config: dict, directory: Path) -> None:
    """Resuming must use exactly the same recipe and derived row/input records."""
    for name, expected in run_records(config).items():
        if json.loads((directory / name).read_text()) != expected:
            raise ValueError(f"Run recipe changed: {name}; use the original configuration")
