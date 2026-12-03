"""Retrain one selected nine-channel member on the entire training.h5."""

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
from torch.nn import functional as F

from lcz_ensemble.augmentation import augment_pair
from lcz_ensemble.densenet_run import load_final_freeze
from lcz_ensemble.metrics import classification_metrics
from lcz_ensemble.models import build_densenet201_native32
from lcz_ensemble.nine_channel import select_channels
from lcz_ensemble.paired import PairedLCZ42Dataset
from lcz_ensemble.protocol import sha256_file
from lcz_ensemble.runtime import require_cuda
from lcz_ensemble.sr_dataset import SRDataset
from lcz_ensemble.training import _restore_rng_state, _rng_state, _save_checkpoint, make_loader
from lcz_ensemble.utils import save_json
from lcz_ensemble.validation import require_same_run, validate_sr_cache


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--run-dir", dest="final_root", type=Path, required=True)
    p.add_argument("--sr-cache-h5", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--member-id", dest="candidate_id", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after-epoch", type=int)
    p.add_argument("--max-batches", type=int, help="Engineering smoke only")

    args = p.parse_args()
    freeze = load_final_freeze(args.final_root, args.data_dir)
    member = next((m for m in freeze["members"] if m["candidate"]["id"] == args.candidate_id), None)
    if member is None:
        raise ValueError("Unknown final ensemble member")
    candidate, target = member["candidate"], member["epoch"]
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= target:
        raise ValueError("Invalid epoch boundary")
    if args.max_batches is not None and not 1 <= args.max_batches <= 3:
        raise ValueError("Engineering smoke limited to three batches")
    if args.max_batches is None and args.output_dir.name != args.candidate_id:
        raise ValueError("Member output directory must match its ID")
    if args.resume:
        if not (args.output_dir / "last.pt").exists():
            raise FileNotFoundError("Resume requires last.pt")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    cache_manifest = args.final_root / "sr_training_cache.json"
    validate_sr_cache(args.sr_cache_h5, json.loads(cache_manifest.read_text()), args.data_dir / "training.h5")
    require_cuda(bfloat16=True)
    torch.set_num_threads(4)
    seed = candidate["training_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    policy = candidate["policy"]
    if policy == "sr":
        dataset = SRDataset(args.data_dir, args.final_root / "training_rows.json", "train",
                                   args.final_root / "normalization.json", args.sr_cache_h5, "sr")
    else:
        dataset = PairedLCZ42Dataset(args.data_dir, args.final_root / "training_rows.json", "train",
                                     args.final_root / "normalization.json")
    if len(dataset) != 352366:
        raise ValueError("Full-data dataset omits rows")
    config = freeze["config"]
    loader = make_loader(dataset, batch_size=config["batch_size"], num_workers=config["num_workers"],
                         shuffle=True, drop_last=False, seed=seed, persistent_workers=False)
    if len(loader) != math.ceil(352366 / 128):
        raise ValueError("Unexpected number of optimizer steps")
    stats = json.loads((args.final_root / "normalization.json").read_text())["channel_statistics"]["sen2"]
    means = torch.tensor(stats["mean"], device="cuda")[None, :, None, None]
    stds = torch.tensor(stats["std"], device="cuda")[None, :, None, None]
    geometry_rng = torch.Generator().manual_seed(seed + 1000)
    policy_rng = torch.Generator().manual_seed(seed + 2000)
    model = build_densenet201_native32(in_channels=9, num_classes=17).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, config["scheduler_horizon_epochs"], eta_min=1e-5)
    provenance = {
        "freeze_sha256": freeze["freeze_sha256"],
        "commit": freeze["commit"],
        "candidate": candidate,
        "selected_citydev_epoch": target,
        "scheduler_horizon_epochs": 30,
        "batch_size": 128,
        "training_samples": len(dataset),
        "normalization_sha256": sha256_file(args.final_root / "normalization.json"),
        "input_hashes": {"training.h5": sha256_file(args.data_dir / "training.h5")},
        "full_split_sha256": freeze["full_split_sha256"],
        "sr_training_cache_sha256": sha256_file(args.sr_cache_h5),
        "input_size": 64 if policy == "sr" else 32,
        "sr_training_augmentation": "no_ordinary_DA",
        "sr_s1_resize": "bilinear_32_to64",
        "sr_s2_input": "cached_SEN2SRLite",
        "da_augmentation": "synchronized_geometry_plus_policy",
        "model": config["model"],
        "optimizer": "AdamW",
        "amp": "bfloat16",
        "gpu": torch.cuda.get_device_name(),
        "engineering_smoke": args.max_batches is not None,
        "official_validation_loaded": False,
        "official_test_loaded": False,
    }
    history, steps, start_epoch = [], 0, 0
    if args.resume:
        previous = json.loads((args.output_dir / "config.json").read_text())
        require_same_run(previous, provenance)
        saved = torch.load(args.output_dir / "last.pt", map_location="cpu", weights_only=False)
        require_same_run(saved["provenance"], provenance)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, steps, start_epoch = saved["history"], saved["steps"], saved["epoch"]
        _restore_rng_state(saved["rng"])
        geometry_rng.set_state(saved["geometry_rng"])
        policy_rng.set_state(saved["policy_rng"])
        loader.generator.set_state(saved["loader_rng"])
    else:
        save_json(provenance, args.output_dir / "config.json")
    stop = min(target, args.stop_after_epoch or target)
    if start_epoch > stop:
        raise ValueError("Resume starts beyond requested stage")
    for epoch in range(start_epoch, stop):
        started = time.monotonic()
        model.train()
        loss_sum, count = 0.0, 0
        targets, predictions = [], []
        for batch_number, batch in enumerate(loader):
            if args.max_batches is not None and batch_number >= args.max_batches:
                break
            first = batch["sen1"].cuda(non_blocking=True)
            second = batch["sen2"].cuda(non_blocking=True)
            labels = batch["label"].cuda(non_blocking=True)
            if policy == "sr":
                first = F.interpolate(first, size=64, mode="bilinear", align_corners=False,
                                      antialias=True)
            else:
                first, second = augment_pair(first, second, policy, geometry_rng,
                                             policy_rng, means, stds)
            x = select_channels(first, second, candidate["channels"])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at epoch {epoch + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            loss_sum += float(loss.detach()) * len(labels)
            count += len(labels)
            targets.extend(labels.cpu().tolist())
            predictions.extend(logits.detach().argmax(1).cpu().tolist())
            if (batch_number + 1) % 200 == 0:
                print(f"epoch={epoch + 1} batch={batch_number + 1}/{len(loader)}", flush=True)
        if args.max_batches is None and (count != 352366 or steps != (epoch + 1) * len(loader)):
            raise ValueError("Incomplete training epoch or optimizer-step count")
        record = {"epoch": epoch + 1, "train": {"loss": loss_sum / count, "samples": count,
                  **classification_metrics(np.asarray(targets), np.asarray(predictions))},
                  "optimizer_steps": steps, "elapsed_seconds": time.monotonic() - started}
        scheduler.step()
        history.append(record)
        save_json(history, args.output_dir / "history.json")
        _save_checkpoint({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "scheduler": scheduler.state_dict(), "provenance": provenance,
                          "history": history, "steps": steps, "epoch": epoch + 1,
                          "rng": _rng_state(), "geometry_rng": geometry_rng.get_state(),
                          "policy_rng": policy_rng.get_state(), "loader_rng": loader.generator.get_state()},
                         args.output_dir / "last.pt")
        print("NINECH_FINAL_TRAIN_EPOCH", args.candidate_id, epoch + 1, target,
              count, steps, flush=True)
    completed = len(history) == target and args.max_batches is None
    if completed:
        _save_checkpoint({"model": model.state_dict(), "epoch": target,
                          "provenance": provenance}, args.output_dir / "final.pt")
    save_json({"candidate_id": args.candidate_id, "completed": completed,
               "freeze_sha256": freeze["freeze_sha256"], "epochs_completed": len(history),
               "target_epoch": target, "optimizer_steps": steps, "training_samples": len(dataset),
               "final_checkpoint_sha256": sha256_file(args.output_dir / "final.pt") if completed else None},
              args.output_dir / "results.json")
    if completed:
        print("NINECH_FINAL_TRAINING_OK", args.candidate_id, flush=True)


if __name__ == "__main__":
    main()
