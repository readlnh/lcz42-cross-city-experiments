"""Check orchestration without loading models, datasets, or GPU runtimes."""

import subprocess

import pytest

from lcz_ensemble import cli
from lcz_ensemble.config import load_config, write_run_records


def arguments(tmp_path, action, family):
    flags = [action, "--family", family, "--data-dir", str(tmp_path / "data"),
             "--run-dir", str(tmp_path / "run")]
    if family == "densenet":
        flags += ["--sr-source-root", str(tmp_path / "sr"), "--sr-weights-root", str(tmp_path / "weights")]
    else:
        flags += ["--model-dir", str(tmp_path / "model")]
    if action == "predict":
        flags += ["--output-dir", str(tmp_path / "predictions")]
    return flags


@pytest.mark.parametrize("family", ["densenet", "dino_multichannel"])
def test_training_routes_all_and_only_final_members_in_order(tmp_path, monkeypatch, family):
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    cli.main(arguments(tmp_path, "train", family))
    expected = [m["id"] for m in load_config(family)["members"]]
    trainers = [command for command, _ in calls if command[2].startswith("scripts.train.")]
    assert [command[command.index("--member-id") + 1] for command in trainers] == expected
    assert len(trainers) == 10
    assert len(calls) == (12 if family == "densenet" else 11)
    assert all(kwargs == {"cwd": cli.ROOT, "check": True} for _, kwargs in calls)
    assert all("--resume" not in command and "--max-batches" not in command for command, _ in calls)


@pytest.mark.parametrize("family", ["densenet", "dino_multichannel"])
def test_prediction_routes_cache_before_export_and_never_trains(tmp_path, monkeypatch, family):
    config = load_config(family)
    write_run_records(config, tmp_path / "run")
    member_root = tmp_path / "run"
    for member in [m["id"] for m in config["members"]]:
        folder = member_root / member
        folder.mkdir(parents=True)
        (folder / "final.pt").touch()
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **kwargs: calls.append(command))
    cli.main(arguments(tmp_path, "predict", family))
    assert len(calls) == (2 if family == "densenet" else 1)
    assert calls[-1][2].startswith("scripts.eval.")
    assert not any(command[2].startswith("scripts.train.") for command in calls)
    if family == "densenet":
        assert calls[0][2] == "scripts.data.cache_sr_test"
        cache = calls[0][calls[0].index("--output-h5") + 1]
        assert calls[1][calls[1].index("--sr-test-cache-h5") + 1] == cache


@pytest.mark.parametrize("action", ["train", "predict"])
@pytest.mark.parametrize("family", ["densenet", "dino_multichannel"])
def test_dry_run_never_executes_or_creates_files(tmp_path, monkeypatch, capsys, action, family):
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run executed a subprocess")
    monkeypatch.setattr(cli.subprocess, "run", forbidden)
    cli.main(arguments(tmp_path, action, family) + ["--dry-run"])
    assert "scripts." in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []


def test_failed_step_stops_before_training(tmp_path, monkeypatch):
    calls = []

    def fail(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(cli.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        cli.main(arguments(tmp_path, "train", "densenet"))
    assert len(calls) == 1


@pytest.mark.parametrize("action", ["train", "predict"])
def test_existing_outputs_rejected_before_launch(tmp_path, monkeypatch, action):
    (tmp_path / "run").mkdir()
    if action == "predict":
        (tmp_path / "predictions").mkdir()
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("existing output used"))
    with pytest.raises(SystemExit) as error:
        cli.main(arguments(tmp_path, action, "dino_multichannel"))
    assert error.value.code == 2


def test_missing_family_assets_rejected_before_launch(tmp_path):
    with pytest.raises(SystemExit) as error:
        cli.main(["train", "--family", "dino_multichannel", "--data-dir", str(tmp_path), "--dry-run"])
    assert error.value.code == 2


def test_incomplete_ensemble_rejected_before_cache_or_inference(tmp_path, monkeypatch):
    write_run_records(load_config("densenet"), tmp_path / "run")
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("incomplete ensemble launched"))
    with pytest.raises(SystemExit) as error:
        cli.main(arguments(tmp_path, "predict", "densenet"))
    assert error.value.code == 2
