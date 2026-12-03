"""Export the frozen ten-member DINOv3 ensemble on unlabeled testing.h5."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.io import loadmat, savemat
from torch.utils.data import DataLoader, Dataset

from lcz_ensemble.dataset import _sample_to_chw, infer_num_samples, infer_sample_axis
from lcz_ensemble.dino_multichannel import (
    DINOv3MultichannelClassifier,
    prepare_multichannel_input,
)
from lcz_ensemble.dinov3_input_spec import member_spec
from lcz_ensemble.paired import load_channel_statistics
from lcz_ensemble.protocol import sha256_file
from lcz_ensemble.records import read_record
from lcz_ensemble.runtime import require_cuda
from lcz_ensemble.utils import save_json
from lcz_ensemble.validation import (
    require_same_run,
    validate_dino_model,
    validate_dino_selection,
    validate_normalization,
)

EXPECTED_ROWS = 24188
EXPECTED_CLASSES = 17


class UnlabeledPairedTest(Dataset):
    """Read only the two sensor datasets; never open a test label dataset."""

    def __init__(self, data_dir: Path, normalization: Path) -> None:
        self.path = data_dir / "testing.h5"
        self._h5 = None
        with h5py.File(self.path, "r") as source:
            self.count = infer_num_samples(source["sen2"])
            if self.count != EXPECTED_ROWS or infer_num_samples(source["sen1"]) != self.count:
                raise ValueError("Unexpected testing.h5 sensor row counts")
        stats = load_channel_statistics(normalization)
        self.means = {key: torch.tensor(stats[key]["mean"], dtype=torch.float32)[:, None, None]
                      for key in ("sen1", "sen2")}
        self.stds = {key: torch.tensor(stats[key]["std"], dtype=torch.float32)[:, None, None]
                     for key in ("sen1", "sen2")}
        if any(not torch.isfinite(value).all() or (value <= 0).any()
               for value in self.stds.values()):
            raise ValueError("Invalid frozen normalization standard deviations")

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        if self._h5 is None:
            self._h5 = h5py.File(self.path, "r")
        result = {"index": index}
        for key, channels in (("sen1", 8), ("sen2", 10)):
            dataset = self._h5[key]
            raw = dataset[index] if infer_sample_axis(dataset) == 0 else dataset[..., index]
            tensor = torch.from_numpy(_sample_to_chw(np.asarray(raw), channels).astype(np.float32))
            result[key] = (tensor - self.means[key]) / self.stds[key]
        return result

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_h5"] = None
        return state

    def __del__(self) -> None:
        handle = getattr(self, "_h5", None)
        if handle is not None:
            handle.close()


def validate_members(
    root: Path, freeze: dict, member_inputs: dict, *, expected_identity: dict | None = None,
    only_members: list[str] | None = None
) -> dict[str, Path]:
    members = freeze["members"]
    if (members != ["c00", "c01", "c04", "c07", "c09", "c10", "c11", "c12", "c13", "c15"]
            or set(freeze["selected_epochs"]) != set(members)
            or freeze["fusion"] != "equal_mean_of_17_class_softmax"
            or freeze["official_validation_used"] or freeze["official_test_used"]):
        raise ValueError("Frozen ten-member configuration changed")
    expected_identity = expected_identity or {
        "ten_freeze_sha256": sha256_file(root / "recipe.json"),
        "selection_sha256": sha256_file(root / "members.json"),
        "normalization_sha256": sha256_file(root / "normalization.json"),
    }
    checkpoints = {}
    for member in members:
        if only_members is not None and member not in only_members:
            continue
        directory = root / member
        config = json.loads((directory / "config.json").read_text())
        results = json.loads((directory / "results.json").read_text())
        history = json.loads((directory / "history.json").read_text())
        epoch = freeze["selected_epochs"][member]
        spec = member_spec(member_inputs, member)
        if (
            results["complete"] is not True
            or results["completed_epochs"] != epoch
            or results["optimizer_steps"] != epoch * 5506
            or results["training_samples"] != 352366
            or config["candidate_id"] != member
            or config["selected_citydev_epoch"] != epoch
            or config["global_channel_indices"] != list(spec.channels)
            or config["anchor_s2_indices"] != list(spec.anchor_s2_indices)
            or any(config.get(key) != value for key, value in expected_identity.items())
            or config["scheduler_horizon_epochs"] != 6
            or config["steps_per_epoch"] != 5506
            or config["official_validation_loaded"]
            or config["official_test_loaded"]
            or not isinstance(config["gpu"], str)
            or not config["gpu"]
            or config["engineering_smoke"]
            or len(history) != epoch
            or any(
                row["epoch"] != i + 1
                or row["train_samples"] != 352366
                or row["optimizer_steps"] != (i + 1) * 5506
                or not math.isfinite(row["train_loss"])
                for i, row in enumerate(history)
            )
        ):
            raise ValueError(f"Incomplete or changed full-data run: {member}")
        require_same_run(results["provenance"], config)
        checkpoint = directory / "final.pt"
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise ValueError(f"Missing final checkpoint: {member}")

        checkpoints[member] = checkpoint
    return checkpoints


def save_scores(output: Path, name: str, scores: np.ndarray, hashes: dict[str, str]) -> None:
    if (scores.shape != (EXPECTED_ROWS, EXPECTED_CLASSES)
            or not np.isfinite(scores).all() or (scores < 0).any()
            or not np.allclose(scores.sum(1), 1, atol=1e-5)):
        raise ValueError(f"Invalid 17-class probabilities: {name}")
    mat = output / f"{name}_scores.mat"
    txt = output / f"{name}_scores.txt"
    savemat(mat, {"scores": scores, "row_index_0_based": np.arange(EXPECTED_ROWS),
                  "class_id_0_based": np.arange(EXPECTED_CLASSES)}, do_compression=True)
    np.savetxt(txt, scores, fmt="%.9g")
    roundtrip = loadmat(mat)
    if (not np.array_equal(roundtrip["scores"], scores)
            or not np.array_equal(roundtrip["row_index_0_based"].ravel(), np.arange(EXPECTED_ROWS))
            or not np.array_equal(roundtrip["class_id_0_based"].ravel(), np.arange(EXPECTED_CLASSES))
            or not np.allclose(np.loadtxt(txt, dtype=np.float32), scores, atol=1e-6)):
        raise ValueError(f"MAT/TXT roundtrip failed: {name}")
    hashes[mat.name] = sha256_file(mat)
    hashes[txt.name] = sha256_file(txt)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--run-dir", dest="full_root", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    if args.batch_size < 1 or args.batch_size > 32:
        raise ValueError("Use a conservative inference batch size of 1..32")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    root = args.full_root

    freeze = json.loads((root / "recipe.json").read_text())
    validate_dino_selection(freeze, json.loads((root / "members.json").read_text()))
    validate_normalization(root / "normalization.json")
    validate_dino_model(args.model_dir)
    member_inputs = read_record(root / "inputs.json", "inputs_sha256")
    expected_identity = {
        "ten_freeze_sha256": sha256_file(root / "recipe.json"),
        "selection_sha256": sha256_file(root / "members.json"),
        "normalization_sha256": sha256_file(root / "normalization.json"),
        "pretrained_checkpoint_sha256": sha256_file(args.model_dir / "model.safetensors"),
    }
    checkpoints = validate_members(root, freeze, member_inputs, expected_identity=expected_identity)
    require_cuda(bfloat16=True)
    from transformers import AutoModel

    dataset = UnlabeledPairedTest(args.data_dir, root / "normalization.json")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=4, pin_memory=True, persistent_workers=True)
    stats = load_channel_statistics(root / "normalization.json")["sen2"]
    mean = torch.tensor(stats["mean"], device="cuda", dtype=torch.float32)
    std = torch.tensor(stats["std"], device="cuda", dtype=torch.float32)
    args.output_dir.mkdir(parents=True)
    hashes = {}
    sum_scores = np.zeros((EXPECTED_ROWS, EXPECTED_CLASSES), dtype=np.float64)
    for member in freeze["members"]:
        saved = torch.load(checkpoints[member], map_location="cpu", weights_only=False)
        if saved["epoch"] != freeze["selected_epochs"][member]:
            raise ValueError(f"Checkpoint epoch changed: {member}")
        require_same_run(saved["provenance"], json.loads((root / member / "config.json").read_text()))
        backbone = AutoModel.from_pretrained(args.model_dir, local_files_only=True,
                                             torch_dtype=torch.float32)
        model = DINOv3MultichannelClassifier(backbone, backbone.config.hidden_size)
        model.load_state_dict(saved["model"], strict=True)
        model = model.cuda().eval()
        del saved, backbone
        spec = member_spec(member_inputs, member)
        parts = []
        next_index = 0
        with torch.inference_mode():
            for batch in loader:
                indices = batch["index"].numpy()
                if not np.array_equal(indices, np.arange(next_index, next_index + len(indices))):
                    raise ValueError("Testing row order changed")
                next_index += len(indices)
                nine = prepare_multichannel_input(
                    batch["sen1"].cuda(non_blocking=True),
                    batch["sen2"].cuda(non_blocking=True),
                    mean, std, spec, image_size=128)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(nine).float()
                parts.append(logits.softmax(1).cpu().numpy())
        if next_index != EXPECTED_ROWS:
            raise ValueError("Incomplete testing.h5 inference")
        scores = np.concatenate(parts).astype(np.float32)
        save_scores(args.output_dir, member, scores, hashes)
        sum_scores += scores.astype(np.float64)
        print("DINO_FULL_TEST_MEMBER_OK", member, flush=True)
        del model, parts, scores
        gc.collect()
        torch.cuda.empty_cache()
    ensemble = (sum_scores / len(freeze["members"])).astype(np.float32)
    save_scores(args.output_dir, "ensemble_mean", ensemble, hashes)
    (args.output_dir / "README.txt").write_text(
        "Frozen ten-member nine-band DINOv3 ensemble. Rows 0..24187 match testing.h5 "
        "in ascending order; columns 0..16 are LCZ class IDs. Each score is a softmax "
        "probability; ensemble_mean_scores is their equal arithmetic mean. No test "
        "labels were read.\n", encoding="utf-8")
    hashes["README.txt"] = sha256_file(args.output_dir / "README.txt")
    save_json(
        {
            "complete": True,
            "stage": "unlabeled_official_test_export",
            "freeze_sha256": expected_identity["ten_freeze_sha256"],
            "selection_sha256": expected_identity["selection_sha256"],
            "normalization_sha256": expected_identity["normalization_sha256"],
            "members": freeze["members"],
            "selected_epochs": freeze["selected_epochs"],
            "fusion": freeze["fusion"],
            "test_samples": EXPECTED_ROWS,
            "classes": EXPECTED_CLASSES,
            "row_order": "testing.h5 ascending zero-based row order",
            "class_order": "LCZ class IDs 0..16",
            "test_labels_loaded": False,
            "files_sha256": hashes,
        },
        args.output_dir / "manifest.json",
    )
    print("DINO_FULL_TEST_EXPORT_OK", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
