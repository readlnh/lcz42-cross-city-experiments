"""Resume decisions shared by the two public ensemble commands."""

from __future__ import annotations

import json
from pathlib import Path

from lcz_ensemble.config import check_run_records


def resume_actions(config: dict, run: Path, data: Path, model: Path | None, *, verify: bool = True,
                   only_member: str | None = None) -> dict[str, str]:
    """Skip validated completed members, resume saved ones, start untouched members."""
    check_run_records(config, run)
    actions = {}
    complete = []
    for member in config["members"]:
        name = member["id"]
        if only_member is not None and name != only_member:
            continue
        directory = run / name
        results = directory / "results.json"
        done = json.loads(results.read_text()) if results.is_file() else {}
        flag = "completed" if config["family"] == "densenet" else "complete"
        if done.get(flag) is True:
            if not (directory / "final.pt").is_file():
                raise ValueError(f"{name}: completed record has no final.pt")
            complete.append(name)
            actions[name] = "skip"
        elif not directory.exists():
            actions[name] = "start"
        elif (directory / "last.pt").is_file() and (directory / "config.json").is_file():
            actions[name] = "resume"
        else:
            raise ValueError(f"{name}: no resumable last.pt/config.json; move the incomplete member directory aside")
    if verify and complete:
        # Reuse the exporters' completion checks; never load a model or execute GPU work.
        from lcz_ensemble.protocol import sha256_file
        from lcz_ensemble.records import read_record

        if config["family"] == "densenet":
            from lcz_ensemble.densenet_run import load_final_freeze
            from scripts.eval.densenet import validate_run

            freeze = load_final_freeze(run, data)
            if freeze["config"] != config["training"]:
                raise ValueError("Run training configuration changed")
            for member in freeze["members"]:
                if member["candidate"]["id"] in complete:
                    validate_run(run, freeze, member)
        else:
            from scripts.eval.dino_multichannel import validate_members

            identity = {"ten_freeze_sha256": sha256_file(run / "recipe.json"),
                        "selection_sha256": sha256_file(run / "members.json"),
                        "normalization_sha256": sha256_file(run / "normalization.json"),
                        "pretrained_checkpoint_sha256": sha256_file(model / "model.safetensors"),
                        "input_hashes": {"training.h5": sha256_file(data / "training.h5")}}
            validate_members(run, json.loads((run / "recipe.json").read_text()),
                             read_record(run / "inputs.json", "inputs_sha256"),
                             expected_identity=identity, only_members=complete)
    return actions
