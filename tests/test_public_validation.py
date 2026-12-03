"""Portable public workflows: engineering fixtures only, no GPU training."""

import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from lcz_ensemble import validation
from lcz_ensemble.config import load_config, run_records, write_run_records
from lcz_ensemble.densenet_run import load_final_freeze
from lcz_ensemble.protocol import load_split_artifact, sha256_file
from lcz_ensemble.records import read_record, record_with_id
from scripts.data import cache_sr_training, prepare_run
from scripts.train import dino_multichannel as dino

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "configs/citydev"


@pytest.fixture
def training_inputs(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    # Chunked empty sensor datasets allocate only headers, not the full image data.
    with h5py.File(data / "training.h5", "w") as handle:
        for name, channels in (("sen1", 8), ("sen2", 10)):
            handle.create_dataset(name, shape=(352366, 32, 32, channels), chunks=(1, 32, 32, channels), dtype="float32")
        handle.create_dataset("label", data=np.zeros(352366, dtype=np.uint8))
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dinov3_vit",
                "hidden_size": 1024,
                "num_hidden_layers": 24,
                "patch_size": 16,
            }
        )
    )
    (model / "model.safetensors").write_bytes(b"not real weights; preflight fixture only")
    return data, model


def dino_args(data, model, tmp_path):
    recipe = tmp_path / "recipe"
    write_run_records(load_config("dino_multichannel"), recipe)
    return ["train", "--data-dir", str(data), "--model-dir", str(model),
            "--run-dir", str(recipe), "--member-id", "c00", "--output-dir", str(tmp_path / "run"), "--preflight"]


def test_dino_default_preflight_ignores_historical_source_hash(training_inputs, tmp_path, monkeypatch, capsys):
    data, model = training_inputs
    real_hash = dino.sha256_file
    monkeypatch.setattr(
        dino, "sha256_file", lambda path: "changed-source" if str(path).endswith(".py") else real_hash(path)
    )
    monkeypatch.setattr(sys, "argv", dino_args(data, model, tmp_path))
    dino.main()
    assert "DINO_FULL_PREFLIGHT_OK c00 3" in capsys.readouterr().out
    assert not (tmp_path / "run").exists()


def test_dino_preflight_still_rejects_wrong_architecture(training_inputs, tmp_path, monkeypatch):
    data, model = training_inputs
    config = json.loads((model / "config.json").read_text())
    config["hidden_size"] = 768
    (model / "config.json").write_text(json.dumps(config))
    monkeypatch.setattr(sys, "argv", dino_args(data, model, tmp_path))
    with pytest.raises(ValueError, match="ViT-L/16"):
        dino.main()


def test_training_data_validation_keeps_shape_and_label_guards(training_inputs):
    data, _ = training_inputs
    validation.validate_training_data(data)
    with h5py.File(data / "training.h5", "a") as handle:
        handle["label"][10] = 99
    with pytest.raises(ValueError, match="label"):
        validation.validate_training_data(data)


def test_normalization_requires_train_only_finite_positive_statistics(tmp_path):
    path = tmp_path / "normalization.json"
    record = json.loads((PROVENANCE / "citydev_normalization.json").read_text())
    record["channel_statistics"]["sen1"]["std"][0] = 0
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="normalization"):
        validation.validate_normalization(path)


def test_resume_allows_source_location_time_and_gpu_metadata_changes():
    old = {
        "source_sha256": {"train.py": "old"},
        "commit": "old",
        "gpu": "A40",
        "source_path": "/old/data",
        "source_mtime_ns": 1,
        "input_hashes": {"training.h5": "content"},
        "batch_size": 128,
        "seed": 1,
    }
    new = {
        **old,
        "source_sha256": {"train.py": "new"},
        "commit": "new",
        "gpu": "H100",
        "source_path": "/new/data",
        "source_mtime_ns": 2,
    }
    validation.require_same_run(old, new)


@pytest.mark.parametrize(
    "key,value",
    [
        ("batch_size", 64),
        ("seed", 2),
        ("input_hashes", {"training.h5": "different"}),
        ("pretrained_checkpoint_sha256", "different"),
        ("normalization_sha256", "different"),
        ("candidate", {"id": "c01", "channels": [0, 1, 2]}),
    ],
)
def test_resume_rejects_recipe_and_input_content_changes(key, value):
    old = {
        "batch_size": 128,
        "seed": 1,
        "input_hashes": {"training.h5": "same"},
        "pretrained_checkpoint_sha256": "same",
        "normalization_sha256": "same",
        "candidate": {"id": "c01", "channels": [1, 2, 3]},
    }
    with pytest.raises(ValueError, match="Run/resume"):
        validation.require_same_run(old, {**old, key: value})


def test_records_recompute_content_ids_without_historical_seals(tmp_path):
    path = tmp_path / "record.json"
    record = record_with_id({"values": [1, 2]}, "seal")
    record["values"] = [1, 3]
    path.write_text(json.dumps(record))
    assert read_record(path, "seal")["values"] == [1, 3]
    record = {"splits": {"train": [0, 1]}, "split_sha256": "old"}
    path.write_text(json.dumps(record))
    assert load_split_artifact(path)["splits"] == {"train": [0, 1]}


def test_git_metadata_does_not_require_a_git_checkout(tmp_path):
    assert validation.git_revision(tmp_path) is None


def test_dense_preparation_and_copied_run_do_not_depend_on_source_or_mtime(training_inputs, tmp_path, monkeypatch):
    data, _ = training_inputs
    cache = tmp_path / "cache.h5"
    with h5py.File(cache, "w") as handle:
        handle.create_dataset("sr_sen2", shape=(352366, 64, 64, 10), chunks=(1, 64, 64, 10), dtype="float16")
        handle.attrs["completed_rows"] = 352366
    manifest = {
        "scope": "training.h5_only",
        "complete": True,
        "completed_rows": 352366,
        "output_shape": [352366, 64, 64, 10],
        "source_h5_sha256": sha256_file(data / "training.h5"),
        "cache_h5_sha256": sha256_file(cache),
        "cache_h5_bytes": cache.stat().st_size,
        "sr_source_sha256": {},
        "sr_weights_sha256": {},
        "pipeline_sha256": {},
    }
    metadata = tmp_path / "cache.json"
    metadata.write_text(json.dumps(manifest))
    run = tmp_path / "dense"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--family", "densenet",
            "--sr-cache-h5",
            str(cache),
            "--data-dir",
            str(data),
            "--output-dir",
            str(run),
        ],
    )
    prepare_run.main()
    relocated = tmp_path / "relocated"
    shutil.copytree(run, relocated)
    relocated_data = tmp_path / "relocated_data"
    shutil.copytree(data, relocated_data)
    (relocated_data / "training.h5").touch()
    assert len(load_final_freeze(relocated, relocated_data)["members"]) == 10
    # Cache relocation is accepted, but a different dataset's bytes are not.
    validation.validate_sr_cache(cache, manifest, relocated_data / "training.h5")
    with h5py.File(relocated_data / "training.h5", "a") as handle:
        handle["sen1"][0, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="different input content"):
        validation.validate_sr_cache(cache, manifest, relocated_data / "training.h5")
    with pytest.raises(ValueError, match="input contents changed"):
        load_final_freeze(relocated, relocated_data)


def test_cache_entry_has_a_clear_cpu_error_instead_of_missing_runtime_import(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cache",
            "--training-h5",
            str(tmp_path / "training.h5"),
            "--source-root",
            str(tmp_path),
            "--weights-root",
            str(tmp_path),
            "--output-h5",
            str(tmp_path / "cache.h5"),
        ],
    )
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA-enabled PyTorch"):
        cache_sr_training.main()


@pytest.mark.parametrize(
    "subsets",
    [
        {"train": [0, 0]},
        {"train": [0], "dev": [0]},
        {"train": [-1, 0]},
        {"train": [0, 3]},
        {"train": [0.5, 1]},
    ],
)
def test_invalid_split_rows_fail(tmp_path, subsets):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"num_samples": 2, "splits": subsets}))
    with pytest.raises(ValueError, match="[Ss]plit"):
        load_split_artifact(path)


def test_dino_export_checks_completion_without_historical_checkpoint_bytes(tmp_path):
    from lcz_ensemble.dinov3_input_spec import member_spec
    from scripts.eval.dino_multichannel import validate_members

    records = run_records(load_config("dino_multichannel"))
    freeze = records["recipe.json"]
    selection = record_with_id(records["inputs.json"], "inputs_sha256")
    identity = {"normalization_sha256": "this-run-normalization"}
    for member in freeze["members"]:
        epoch = freeze["selected_epochs"][member]
        spec = member_spec(selection, member)
        directory = tmp_path / member
        directory.mkdir(parents=True)
        config = {
            **identity, "candidate_id": member, "selected_citydev_epoch": epoch,
            "global_channel_indices": list(spec.channels), "anchor_s2_indices": list(spec.anchor_s2_indices),
            "scheduler_horizon_epochs": 6, "steps_per_epoch": 5506,
            "official_validation_loaded": False, "official_test_loaded": False,
            "gpu": "a different GPU", "engineering_smoke": False,
        }
        history = [{"epoch": i + 1, "train_samples": 352366, "optimizer_steps": (i + 1) * 5506,
                    "train_loss": 1.0} for i in range(epoch)]
        results = {"complete": True, "completed_epochs": epoch, "optimizer_steps": epoch * 5506,
                   "training_samples": 352366, "provenance": config}
        for name, value in (("config", config), ("results", results), ("history", history)):
            (directory / f"{name}.json").write_text(json.dumps(value))
        # Only the completion validator is called; these are not loaded as model states.
        (directory / "final.pt").write_bytes(b"checkpoint-validation fixture")
    assert len(validate_members(tmp_path, freeze, selection, expected_identity=identity)) == 10
    results["complete"] = False
    (directory / "results.json").write_text(json.dumps(results))
    with pytest.raises(ValueError, match="Incomplete"):
        validate_members(tmp_path, freeze, selection, expected_identity=identity)


def test_documented_dino_run_root_works_without_individual_config_flags(training_inputs, tmp_path, monkeypatch, capsys):
    data, model = training_inputs
    run = tmp_path / "dino"
    monkeypatch.setattr(sys, "argv", ["prepare", "--family", "dino_multichannel",
                                      "--data-dir", str(data), "--output-dir", str(run)])
    prepare_run.main()
    monkeypatch.setattr(sys, "argv", [
        "train", "--data-dir", str(data), "--model-dir", str(model),
        "--run-dir", str(run), "--member-id", "c00",
        "--output-dir", str(run / "c00"), "--preflight",
    ])
    dino.main()
    assert "DINO_FULL_PREFLIGHT_OK c00 3" in capsys.readouterr().out
    assert not (run / "c00").exists()
