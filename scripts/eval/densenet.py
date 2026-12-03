"""Export ten selected nine-channel members and their equal-mean test scores."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.io import loadmat, savemat
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from lcz_ensemble.dataset import _sample_to_chw, infer_num_samples, infer_sample_axis
from lcz_ensemble.densenet_run import load_final_freeze
from lcz_ensemble.models import build_densenet201_native32
from lcz_ensemble.nine_channel import select_channels
from lcz_ensemble.paired import load_channel_statistics
from lcz_ensemble.protocol import sha256_file
from lcz_ensemble.runtime import require_cuda
from lcz_ensemble.utils import save_json
from lcz_ensemble.validation import validate_sr_cache


class UnlabeledNineChannelDataset(Dataset):
    def __init__(self, data_dir: Path, normalization: Path, sr_cache: Path | None):
        self.path = data_dir / "testing.h5"
        self.cache_path = sr_cache
        self._h5 = None
        self._cache = None
        with h5py.File(self.path) as source:
            self.count = infer_num_samples(source["sen2"])
            if self.count != 24188 or infer_num_samples(source["sen1"]) != self.count:
                raise ValueError("Unexpected test row count")
        if sr_cache is not None:
            with h5py.File(sr_cache) as cache:
                if cache["sr_sen2"].shape != (24188, 64, 64, 10):
                    raise ValueError("Unexpected test SR cache shape")
        stats = load_channel_statistics(normalization)
        self.means = {name: torch.tensor(stats[name]["mean"], dtype=torch.float32)[:, None, None]
                      for name in ("sen1", "sen2")}
        self.stds = {name: torch.tensor(stats[name]["std"], dtype=torch.float32)[:, None, None]
                     for name in ("sen1", "sen2")}

    def __len__(self):
        return self.count

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        state["_cache"] = None
        return state

    def __getitem__(self, index):
        if self._h5 is None:
            self._h5 = h5py.File(self.path, "r")
        first_raw = self._h5["sen1"]
        first = first_raw[index] if infer_sample_axis(first_raw) == 0 else first_raw[..., index]
        first = torch.from_numpy(_sample_to_chw(np.asarray(first), 8).astype(np.float32))
        first = (first - self.means["sen1"]) / self.stds["sen1"]
        if self.cache_path is None:
            second_raw = self._h5["sen2"]
            second = second_raw[index] if infer_sample_axis(second_raw) == 0 else second_raw[..., index]
        else:
            if self._cache is None:
                self._cache = h5py.File(self.cache_path, "r")
            second = self._cache["sr_sen2"][index]
        second = torch.from_numpy(_sample_to_chw(np.asarray(second), 10).astype(np.float32))
        second = (second - self.means["sen2"]) / self.stds["sen2"]
        return {"sen1": first, "sen2": second, "index": index}


def validate_run(root: Path, freeze: dict, member: dict) -> Path:
    candidate = member["candidate"]
    name, epoch = candidate["id"], member["epoch"]
    directory = root / name
    results = json.loads((directory / "results.json").read_text())
    provenance = json.loads((directory / "config.json").read_text())
    history = json.loads((directory / "history.json").read_text())
    checkpoint = directory / "final.pt"
    steps = math.ceil(352366 / 128) * epoch
    if (
        results["candidate_id"] != name
        or results["completed"] is not True
        or results["freeze_sha256"] != freeze["freeze_sha256"]
        or results["epochs_completed"] != epoch
        or results["target_epoch"] != epoch
        or results["optimizer_steps"] != steps
        or results["final_checkpoint_sha256"] != sha256_file(checkpoint)
        or provenance["candidate"] != candidate
        or provenance["selected_citydev_epoch"] != epoch
        or provenance["freeze_sha256"] != freeze["freeze_sha256"]
        or provenance["official_validation_loaded"] is not False
        or provenance["official_test_loaded"] is not False
        or provenance["engineering_smoke"] is not False
        or not isinstance(provenance["gpu"], str)
        or not provenance["gpu"]
        or len(history) != epoch
        or [row["epoch"] for row in history] != list(range(1, epoch + 1))
        or any(
            row["train"]["samples"] != 352366 or row["optimizer_steps"] != (i + 1) * math.ceil(352366 / 128)
            for i, row in enumerate(history)
        )
    ):
        raise ValueError(f"Incomplete or inconsistent full-training run: {name}")
    if provenance.get("normalization_sha256") and provenance["normalization_sha256"] != sha256_file(
        root / "normalization.json"
    ):
        raise ValueError("Training normalization differs from export normalization")
    return checkpoint


def score_valid(scores: np.ndarray):
    if (scores.shape != (24188, 17) or not np.isfinite(scores).all()
            or (scores < 0).any() or not np.allclose(scores.sum(1), 1, atol=1e-5)):
        raise ValueError("Invalid softmax scores")


def save_matrix(output: Path, stem: str, scores: np.ndarray, logits: np.ndarray | None,
                hashes: dict[str, str]):
    score_valid(scores)
    if logits is not None and (logits.shape != scores.shape or not np.isfinite(logits).all()):
        raise ValueError("Invalid raw logits")
    contents = {"scores": scores, "row_index_0_based": np.arange(24188, dtype=np.int64),
                "class_id_0_based": np.arange(17, dtype=np.int64)}
    if logits is not None:
        contents["raw_logits"] = logits
    mat = output / f"{stem}_scores.mat"
    txt = output / f"{stem}_scores.txt"
    savemat(mat, contents, do_compression=True)
    np.savetxt(txt, scores, fmt="%.9g")
    paths = [mat, txt]
    if logits is not None:
        raw_txt = output / f"{stem}_raw_logits.txt"
        np.savetxt(raw_txt, logits, fmt="%.9g")
        paths.append(raw_txt)
    roundtrip = loadmat(mat)
    if (not np.array_equal(roundtrip["row_index_0_based"].ravel(), np.arange(24188))
            or not np.array_equal(roundtrip["class_id_0_based"].ravel(), np.arange(17))
            or not np.array_equal(roundtrip["scores"], scores)
            or not np.allclose(np.loadtxt(txt, dtype=np.float32), scores, atol=1e-6)):
        raise ValueError("MAT/TXT score round-trip differs")
    if logits is not None and (not np.array_equal(roundtrip["raw_logits"], logits)
                               or not np.allclose(np.loadtxt(paths[-1], dtype=np.float32), logits,
                                                  atol=1e-5)):
        raise ValueError("MAT/TXT logits round-trip differs")
    for path in paths:
        hashes[path.name] = sha256_file(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--run-dir", dest="final_root", type=Path, required=True)
    p.add_argument("--sr-test-cache-h5", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)

    args = p.parse_args()
    freeze = load_final_freeze(args.final_root, args.data_dir)
    if freeze["official_test_authorized_after_training"] is not True:
        raise ValueError("Official test inference not authorized by freeze")
    checkpoints = {m["candidate"]["id"]: validate_run(args.final_root, freeze, m) for m in freeze["members"]}
    cache_manifest_path = args.sr_test_cache_h5.with_suffix(".json")
    cache_manifest = json.loads(cache_manifest_path.read_text())
    validate_sr_cache(args.sr_test_cache_h5, cache_manifest, args.data_dir / "testing.h5", rows=24188)
    if cache_manifest["freeze_sha256"] != freeze["freeze_sha256"]:
        raise ValueError("SR test cache belongs to another run recipe")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    require_cuda(bfloat16=True)
    args.output_dir.mkdir(parents=True)
    original = UnlabeledNineChannelDataset(args.data_dir, args.final_root / "normalization.json", None)
    sr = UnlabeledNineChannelDataset(args.data_dir, args.final_root / "normalization.json", args.sr_test_cache_h5)
    loaders = {name: DataLoader(ds, batch_size=128, num_workers=4, shuffle=False, pin_memory=True)
               for name, ds in (("original", original), ("sr", sr))}
    hashes = {}
    total = np.zeros((24188, 17), dtype=np.float64)
    for member in freeze["members"]:
        candidate = member["candidate"]
        name = candidate["id"]
        saved = torch.load(checkpoints[name], map_location="cpu", weights_only=False)
        if (saved["epoch"] != member["epoch"]
                or saved["provenance"]["freeze_sha256"] != freeze["freeze_sha256"]):
            raise ValueError("Final checkpoint epoch or provenance differs")
        model = build_densenet201_native32(in_channels=9, num_classes=17).cuda().eval()
        model.load_state_dict(saved["model"])
        scores_parts, logits_parts, indices = [], [], []
        loader = loaders["sr" if candidate["policy"] == "sr" else "original"]
        with torch.inference_mode():
            for batch in loader:
                first = batch["sen1"].cuda(non_blocking=True)
                second = batch["sen2"].cuda(non_blocking=True)
                if candidate["policy"] == "sr":
                    first = F.interpolate(first, size=64, mode="bilinear", align_corners=False,
                                          antialias=True)
                x = select_channels(first, second, candidate["channels"])
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(x).float()
                logits_parts.append(logits.cpu().numpy())
                scores_parts.append(logits.softmax(1).cpu().numpy())
                indices.append(batch["index"].numpy())
        if not np.array_equal(np.concatenate(indices), np.arange(24188)):
            raise ValueError("Test sample order differs")
        scores = np.concatenate(scores_parts).astype(np.float32)
        logits = np.concatenate(logits_parts).astype(np.float32)
        save_matrix(args.output_dir, name, scores, logits, hashes)
        total += scores.astype(np.float64)
        print("NINECH_FINAL_TEST_MEMBER_OK", name, flush=True)
        del model, saved
        torch.cuda.empty_cache()
    ensemble = (total / 10).astype(np.float32)
    save_matrix(args.output_dir, "ensemble_mean", ensemble, None, hashes)
    (args.output_dir / "members.json").write_bytes((args.final_root / "members.json").read_bytes())
    (args.output_dir / "README.txt").write_text(
        "Ten selected nine-channel DenseNet201 models. Each fixed mask has 3 Sentinel-1 and 6 Sentinel-2 channels.\n"
        "Rows 0..24187 match testing.h5 rows; columns 0..16 are LCZ class IDs. No test labels were read.\n"
        "Each *_scores.txt and MAT 'scores' is softmax probability; per-model MAT 'raw_logits'\n"
        "and *_raw_logits.txt contain pre-softmax logits. ensemble_mean_scores is the equal\n"
        "mean of all ten model softmax matrices. Masks, DA/SR and epochs were chosen on City-Dev.\n")
    for name in ("members.json", "README.txt"):
        hashes[name] = sha256_file(args.output_dir / name)
    metadata = {"freeze_sha256": freeze["freeze_sha256"],
                "selection_sha256": freeze["selection_file_sha256"],
                "members": freeze["members"], "test_samples": 24188, "classes": 17,
                "row_order": "testing.h5 zero-based ascending rows",
                "class_order": "LCZ class IDs 0..16",
                "ensemble_rule": freeze["config"]["ensemble_rule"],
                "sr_test_cache_manifest_sha256": sha256_file(cache_manifest_path),
                "official_test_labels_loaded": False,
                "official_test_used_for_selection": False,
                "files_sha256": hashes}
    save_json(metadata, args.output_dir / "metadata.json")
    print("NINECH_FINAL_TEST_EXPORT_OK", len(freeze["members"]), flush=True)


if __name__ == "__main__":
    main()
