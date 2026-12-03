"""Exercise ensemble resume decisions with tiny CPU metadata fixtures only."""

import json

import pytest

from lcz_ensemble import cli
from lcz_ensemble.config import load_config, write_run_records
from lcz_ensemble.protocol import sha256_file
from lcz_ensemble.run_state import resume_actions


def write_json(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def interrupted_run(tmp_path):
    config = load_config("dino_multichannel")
    run, data, model = (tmp_path / name for name in ("run", "data", "model"))
    data.mkdir()
    model.mkdir()
    (data / "training.h5").write_bytes(b"not sensor data; identity fixture")
    (model / "model.safetensors").write_bytes(b"not model weights; identity fixture")
    write_run_records(config, run)
    member = config["members"][0]
    folder = run / member["id"]
    folder.mkdir()
    from lcz_ensemble.dinov3_input_spec import input_spec

    spec = input_spec(member["channels"])
    identity = {"ten_freeze_sha256": sha256_file(run / "recipe.json"),
                "selection_sha256": sha256_file(run / "members.json"),
                "normalization_sha256": sha256_file(run / "normalization.json"),
                "pretrained_checkpoint_sha256": sha256_file(model / "model.safetensors"),
                "input_hashes": {"training.h5": sha256_file(data / "training.h5")}}
    saved = {**identity, "candidate_id": member["id"], "selected_citydev_epoch": member["epochs"],
             "global_channel_indices": member["channels"], "anchor_s2_indices": list(spec.anchor_s2_indices),
             "scheduler_horizon_epochs": 6, "steps_per_epoch": 5506, "gpu": "fixture",
             "official_validation_loaded": False, "official_test_loaded": False, "engineering_smoke": False}
    write_json(folder / "config.json", saved)
    write_json(folder / "results.json", {"complete": True, "completed_epochs": member["epochs"],
                                        "optimizer_steps": member["epochs"] * 5506,
                                        "training_samples": 352366, "provenance": saved})
    write_json(folder / "history.json", [{"epoch": i + 1, "train_samples": 352366,
                                         "optimizer_steps": (i + 1) * 5506, "train_loss": 1.0}
                                        for i in range(member["epochs"])])
    (folder / "final.pt").write_bytes(b"completion fixture; not a model state")
    second = run / config["members"][1]["id"]
    second.mkdir()
    (second / "config.json").write_text("{}")
    (second / "last.pt").write_bytes(b"resume fixture; never loaded")
    return config, run, data, model


def test_resume_skips_validated_complete_resumes_saved_and_starts_untouched(interrupted_run):
    config, run, data, model = interrupted_run
    actions = resume_actions(config, run, data, model)
    assert list(actions.values()) == ["skip", "resume"] + ["start"] * 8


def test_resume_rejects_changed_training_input_even_for_completed_members(interrupted_run):
    config, run, data, model = interrupted_run
    (data / "training.h5").write_bytes(b"different input content")
    with pytest.raises(ValueError, match="changed full-data run"):
        resume_actions(config, run, data, model)


def test_resume_does_not_skip_incomplete_or_corrupt_completion(interrupted_run):
    config, run, data, model = interrupted_run
    folder = run / config["members"][0]["id"]
    write_json(folder / "history.json", [])
    with pytest.raises(ValueError, match="changed full-data run"):
        resume_actions(config, run, data, model)


def test_resume_does_not_overwrite_unrecoverable_member(interrupted_run):
    config, run, data, model = interrupted_run
    (run / config["members"][2]["id"]).mkdir()
    with pytest.raises(ValueError, match="move the incomplete member"):
        resume_actions(config, run, data, model)


def test_resume_rejects_edited_recipe(interrupted_run):
    config, run, data, model = interrupted_run
    snapshot = json.loads((run / "ensemble.json").read_text())
    snapshot["members"][0]["epochs"] += 1
    write_json(run / "ensemble.json", snapshot)
    with pytest.raises(ValueError, match="Run recipe changed"):
        resume_actions(config, run, data, model)


def test_same_cli_resumes_ensemble_without_preparing_again(interrupted_run, monkeypatch):
    config, run, data, model = interrupted_run
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **kwargs: calls.append(command))
    cli.main(["train", "--family", "dino_multichannel", "--data-dir", str(data),
              "--model-dir", str(model), "--run-dir", str(run), "--resume"])
    assert len(calls) == 9
    assert all(c[2] == "scripts.train.dino_multichannel" for c in calls)
    assert "--resume" in calls[0]
    assert all("--resume" not in c for c in calls[1:])
    assert config["members"][0]["id"] not in [c[c.index("--member-id") + 1] for c in calls]


def test_resume_dry_run_never_reads_data_or_starts_gpu_work(interrupted_run, monkeypatch, capsys):
    _, run, data, model = interrupted_run
    (data / "training.h5").unlink()
    (model / "model.safetensors").unlink()
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("dry-run executed a step"))
    cli.main(["train", "--family", "dino_multichannel", "--data-dir", str(data),
              "--model-dir", str(model), "--run-dir", str(run), "--resume", "--dry-run"])
    assert "--resume" in capsys.readouterr().out


def test_member_selection_can_resume_one_member_without_touching_other_failures(interrupted_run, monkeypatch, capsys):
    config, run, data, model = interrupted_run
    (run / config["members"][2]["id"]).mkdir()  # An unrelated failed member must stay untouched.
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("completed selected member was rerun"))
    cli.main(["train", "--family", "dino_multichannel", "--data-dir", str(data),
              "--model-dir", str(model), "--run-dir", str(run), "--resume", "--member-id", "c00"])
    assert "already complete" in capsys.readouterr().out


def test_densenet_resume_uses_the_same_validated_skip_and_continue_flow(tmp_path, monkeypatch):
    from lcz_ensemble import densenet_run
    from lcz_ensemble.config import run_records

    config = load_config("densenet")
    run = tmp_path / "run"
    write_run_records(config, run)
    member = run_records(config)["members.json"]["selected_models"][0]
    name, epoch = member["candidate"]["id"], member["epoch"]
    folder = run / name
    folder.mkdir()
    checkpoint = folder / "final.pt"
    checkpoint.write_bytes(b"not weights; completion validator fixture")
    freeze = {"freeze_sha256": "fixture", "config": config["training"], "members": [member]}
    # Input/manifest validation itself is covered by the sparse-HDF5 preparation test.
    monkeypatch.setattr(densenet_run, "load_final_freeze", lambda *a: freeze)
    saved = {"candidate": member["candidate"], "selected_citydev_epoch": epoch,
             "freeze_sha256": "fixture", "official_validation_loaded": False,
             "official_test_loaded": False, "engineering_smoke": False, "gpu": "fixture"}
    steps = 2753
    write_json(folder / "config.json", saved)
    write_json(folder / "results.json", {"candidate_id": name, "completed": True,
                                        "freeze_sha256": "fixture", "epochs_completed": epoch,
                                        "target_epoch": epoch, "optimizer_steps": steps * epoch,
                                        "final_checkpoint_sha256": sha256_file(checkpoint)})
    write_json(folder / "history.json", [{"epoch": i + 1, "train": {"samples": 352366},
                                         "optimizer_steps": steps * (i + 1)} for i in range(epoch)])
    second = run / config["members"][1]["id"]
    second.mkdir()
    (second / "config.json").write_text("{}")
    (second / "last.pt").write_bytes(b"not a model state")
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **kwargs: calls.append(command))
    cli.main(["train", "--family", "densenet", "--data-dir", str(tmp_path / "data"),
              "--sr-source-root", str(tmp_path / "sr"), "--sr-weights-root", str(tmp_path / "weights"),
              "--run-dir", str(run), "--resume"])
    assert len(calls) == 9
    assert all(c[2] == "scripts.train.densenet" for c in calls)
    assert "--resume" in calls[0]
    assert all("--resume" not in c for c in calls[1:])
    checkpoint.write_bytes(b"changed completion fixture")
    with pytest.raises(ValueError, match="inconsistent full-training run"):
        resume_actions(config, run, tmp_path / "data", None)
