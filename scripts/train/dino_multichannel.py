"""Retrain one final DINO multichannel member on all labelled training rows."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lcz_ensemble.dino_multichannel import (
    DINOv3MultichannelClassifier,
    prepare_multichannel_input,
)
from lcz_ensemble.dinov3_input_spec import member_spec
from lcz_ensemble.paired import PairedLCZ42Dataset
from lcz_ensemble.protocol import load_split_artifact, sha256_file
from lcz_ensemble.records import read_record
from lcz_ensemble.runtime import require_cuda
from lcz_ensemble.training import _restore_rng_state, _rng_state, _save_checkpoint, make_loader
from lcz_ensemble.utils import save_json
from lcz_ensemble.validation import (
    git_revision,
    require_same_run,
    validate_dino_model,
    validate_dino_selection,
    validate_normalization,
    validate_training_data,
)


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", dest="full_root", type=Path, default=Path("outputs/dino_multichannel"))
    run_files = {"full-split": "training_rows.json", "normalization": "normalization.json",
                 "selection": "members.json", "ten-freeze": "recipe.json",
                 "member-inputs": "inputs.json"}
    for name in ("data-dir", "full-split", "normalization", "selection", "ten-freeze",
                 "member-inputs", "model-dir", "output-dir"):
        p.add_argument("--" + name, type=Path, required=name not in run_files)
    p.add_argument("--member-id", dest="candidate_id", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--smoke-steps", type=int, default=0)
    args = p.parse_args()
    for flag, filename in run_files.items():
        attribute = flag.replace("-", "_")
        if getattr(args, attribute) is None:
            setattr(args, attribute, args.full_root / filename)
    return args


def main() -> None:
    args = parse()
    root = Path(__file__).resolve().parents[2]

    ten = json.loads(args.ten_freeze.read_text())
    validate_dino_selection(ten, json.loads(args.selection.read_text()))
    if args.candidate_id not in ten["members"]:
        raise ValueError("Unknown final ensemble member")
    target_epoch = ten["selected_epochs"][args.candidate_id]
    member_inputs = read_record(args.member_inputs, "inputs_sha256")
    spec = member_spec(member_inputs, args.candidate_id)
    if member_inputs["official_validation_used"] or member_inputs["official_test_used"]:
        raise ValueError("Member inputs must not use official holdout labels")
    full_split = load_split_artifact(args.full_split)
    indices = np.asarray(full_split["splits"]["train"], dtype=np.int64)
    if (
        set(full_split["splits"]) != {"train"}
        or full_split["num_samples"] != 352366
        or not np.array_equal(indices, np.arange(352366))
    ):
        raise ValueError("Full split is not exactly the complete training.h5")
    norm = validate_normalization(args.normalization)
    validate_training_data(args.data_dir)
    validate_dino_model(args.model_dir)

    if args.preflight:
        print("DINO_FULL_PREFLIGHT_OK", args.candidate_id, target_epoch, flush=True)
        return
    if args.smoke_steps not in (0, 1):
        raise ValueError("Engineering smoke is limited to one optimizer step")
    require_cuda(bfloat16=True)
    random.seed(20261016)
    np.random.seed(20261016)
    torch.manual_seed(20261016)
    torch.cuda.manual_seed_all(20261016)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    train = PairedLCZ42Dataset(args.data_dir, args.full_split, "train", args.normalization)
    if len(train) != 352366:
        raise ValueError("Training data size changed")
    loader = make_loader(train, batch_size=8, num_workers=4, shuffle=True,
                         drop_last=False, seed=20261016, persistent_workers=False)
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(args.model_dir, local_files_only=True,
                                         torch_dtype=torch.float32)
    backbone.gradient_checkpointing_enable()
    model = DINOv3MultichannelClassifier(backbone, backbone.config.hidden_size).cuda()
    if not all(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Backbone is not fully trainable")
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1e-5},
        {"params": model.classifier.parameters(), "lr": 1e-4},
        {"params": model.adapter.parameters(), "lr": 1e-4},
    ], weight_decay=0.05)
    steps_per_epoch = math.ceil(len(loader) / 8)
    total_steps = steps_per_epoch * 6  # Keep the original six-epoch horizon.
    warmup_steps = max(1, int(total_steps * 0.05))

    def factor(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * step / warmup_steps
        phase = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * (1 + math.cos(math.pi * min(phase, 1))) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    provenance = {
        "git_commit": git_revision(root),
        "architecture": ten["architecture"],
        "candidate_id": args.candidate_id,
        "selected_citydev_epoch": target_epoch,
        "global_channel_indices": list(spec.channels),
        "anchor_s2_indices": list(spec.anchor_s2_indices),
        "ten_freeze_sha256": sha256_file(args.ten_freeze),
        "selection_sha256": sha256_file(args.selection),
        "member_inputs_sha256": sha256_file(args.member_inputs),
        "full_split_sha256": full_split["split_sha256"],
        "normalization_sha256": sha256_file(args.normalization),
        "input_hashes": {"training.h5": sha256_file(args.data_dir / "training.h5")},
        "pretrained_checkpoint_sha256": sha256_file(args.model_dir / "model.safetensors"),
        "training_samples": len(train),
        "batch_size": 8,
        "accumulation": 8,
        "steps_per_epoch": steps_per_epoch,
        "scheduler_horizon_epochs": 6,
        "image_size": 128,
        "backbone_lr": 1e-05,
        "head_adapter_lr": 0.0001,
        "weight_decay": 0.05,
        "seed": 20261016,
        "amp": "bfloat16",
        "gradient_checkpointing": True,
        "gpu": torch.cuda.get_device_name(),
        "engineering_smoke": bool(args.smoke_steps),
        "official_validation_loaded": False,
        "official_test_loaded": False,
    }
    output = args.output_dir
    if args.resume:
        require_same_run(json.loads((output / "config.json").read_text()), provenance)
        saved = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        require_same_run(saved["provenance"], provenance)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, steps, start_epoch = saved["history"], saved["optimizer_steps"], saved["epoch"]
        _restore_rng_state(saved["rng"], loader)
    else:
        output.mkdir(parents=True, exist_ok=False)
        save_json(provenance, output / "config.json")
        history, steps, start_epoch = [], 0, 0
    stats = norm["channel_statistics"]["sen2"]
    mean = torch.tensor(stats["mean"], device="cuda", dtype=torch.float32)
    std = torch.tensor(stats["std"], device="cuda", dtype=torch.float32)
    initial_adapter = model.adapter.weight.detach().clone() if args.smoke_steps else None
    initial_backbone = next(model.backbone.parameters()).detach().clone() if args.smoke_steps else None
    initial_head = next(model.classifier.parameters()).detach().clone() if args.smoke_steps else None
    for epoch in range(start_epoch, target_epoch):
        started = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        samples = 0
        for batch_index, batch in enumerate(loader):
            if args.smoke_steps and batch_index >= 8:
                break
            nine = prepare_multichannel_input(
                batch["sen1"].cuda(non_blocking=True), batch["sen2"].cuda(non_blocking=True),
                mean, std, spec, image_size=128)
            labels = batch["label"].cuda(non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(nine)
                loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            remaining = len(loader) - (batch_index // 8) * 8
            divisor = min(8, remaining)
            (loss / divisor).backward()
            loss_sum += float(loss.detach()) * len(labels)
            samples += len(labels)
            if (batch_index + 1) % 8 == 0 or batch_index + 1 == len(loader):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
            if (batch_index + 1) % 500 == 0:
                print(f"epoch={epoch + 1} train_microbatch={batch_index + 1}/{len(loader)}",
                      flush=True)
        if args.smoke_steps:
            updates = {
                "adapter": bool(torch.any(model.adapter.weight.detach() != initial_adapter)),
                "backbone": bool(torch.any(next(model.backbone.parameters()).detach() != initial_backbone)),
                "head": bool(torch.any(next(model.classifier.parameters()).detach() != initial_head)),
            }
            if samples != 64 or steps != 1 or not all(updates.values()):
                raise RuntimeError(f"Smoke failed: samples={samples}, steps={steps}, updates={updates}")
            save_json({"provenance": provenance, "samples": samples, "loss": loss_sum / samples,
                       "optimizer_steps": steps, "parameter_updates": updates,
                       "complete": True}, output / "smoke.json")
            print("DINO_FULL_SMOKE_OK", args.candidate_id, updates, flush=True)
            return
        if samples != len(train) or steps != (epoch + 1) * steps_per_epoch:
            raise RuntimeError("Incomplete full-data epoch or optimizer-step count")
        history.append({"epoch": epoch + 1, "train_samples": samples,
                        "train_loss": loss_sum / samples, "optimizer_steps": steps,
                        "elapsed_seconds": time.monotonic() - started})
        save_json(history, output / "history.json")
        _save_checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "scheduler": scheduler.state_dict(), "history": history,
                          "optimizer_steps": steps, "epoch": epoch + 1,
                          "provenance": provenance, "rng": _rng_state(loader)}, output / "last.pt")
        print(f"DINO_NINE_FULL epoch={epoch + 1}/{target_epoch} train={samples} "
              f"steps={steps} loss={loss_sum / samples:.6f}", flush=True)
    if start_epoch >= target_epoch:
        raise ValueError("Already completed the selected epoch")
    _save_checkpoint({"model": model.state_dict(), "epoch": target_epoch,
                      "provenance": provenance}, output / "final.pt")
    save_json({"provenance": provenance, "completed_epochs": target_epoch,
               "optimizer_steps": steps, "training_samples": len(train), "complete": True},
              output / "results.json")


if __name__ == "__main__":
    main()
