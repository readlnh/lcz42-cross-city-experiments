"""Cache SEN2SRLite output from unlabeled official-test Sentinel-2 only."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from lcz_ensemble.densenet_run import load_final_freeze
from lcz_ensemble.protocol import sha256_file
from lcz_ensemble.runtime import require_cuda
from lcz_ensemble.sen2sr_lite_loader import load_sen2sr_lite_main
from lcz_ensemble.sr_input import _reflect_to_128
from lcz_ensemble.utils import save_json
from lcz_ensemble.validation import require_same_run, sr_weight_identity


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--run-dir", dest="final_root", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--weights-root", type=Path, required=True)
    p.add_argument("--output-h5", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=16)

    args = p.parse_args()
    freeze = load_final_freeze(args.final_root, args.data_dir)
    actual_weights = sr_weight_identity(args.weights_root)
    if freeze["sr_weights_sha256"] != actual_weights or not 1 <= args.batch_size <= 16:
        raise ValueError("SR model or batch size differs from frozen training preprocessing")
    require_cuda()
    torch.set_num_threads(4)
    test_path = args.data_dir / "testing.h5"
    source_hash = sha256_file(test_path)
    identity = {
        "scope": "unlabeled_testing.h5_only",
        "source_h5_sha256": source_hash,
        "freeze_sha256": freeze["freeze_sha256"],
        "sr_weights_sha256": actual_weights,
        "method": "reflect32_to128__sen2srlite_x4__center128__bilinear64",
        "output_shape": [24188, 64, 64, 10],
        "dtype": "float16",
        "official_test_labels_loaded": False,
        "official_test_used_for_selection": False,
    }
    identity_json = json.dumps(identity, sort_keys=True)
    args.output_h5.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with h5py.File(test_path, "r") as source:
        images = source["sen2"]
        if images.shape != (24188, 32, 32, 10):
            raise ValueError(f"Unexpected test S2 shape: {images.shape}")
        with h5py.File(args.output_h5, "a", libver="latest") as target:
            if "sr_sen2" not in target:
                target.create_dataset("sr_sen2", shape=(24188, 64, 64, 10),
                                      chunks=(16, 64, 64, 10), dtype="float16")
                target.attrs["identity_json"] = identity_json
                target.attrs["completed_rows"] = 0
                target.flush()
            else:
                require_same_run(json.loads(target.attrs["identity_json"]), identity)
            output = target["sr_sen2"]
            if output.shape != (24188, 64, 64, 10) or output.dtype != np.float16:
                raise ValueError("Unexpected test SR cache shape or dtype")
            completed = int(target.attrs["completed_rows"])
            if not 0 <= completed <= 24188:
                raise ValueError("Invalid cache progress")
            model = load_sen2sr_lite_main(args.source_root, args.weights_root, "cuda")
            for start in range(completed, 24188, args.batch_size):
                end = min(start + args.batch_size, 24188)
                raw = torch.from_numpy(np.asarray(images[start:end], dtype=np.float32)
                                       .transpose(0, 3, 1, 2)).cuda()
                with torch.inference_mode():
                    sr = model(_reflect_to_128(raw))
                    if sr.shape != (end - start, 10, 512, 512):
                        raise ValueError("SR model output shape differs")
                    small = F.interpolate(sr[..., 192:320, 192:320], size=(64, 64),
                                          mode="bilinear", align_corners=False, antialias=True)
                    if not torch.isfinite(small).all():
                        raise ValueError("Nonfinite test SR output")
                    block = small.permute(0, 2, 3, 1).cpu().numpy().astype(np.float16)
                    if not np.isfinite(block).all():
                        raise ValueError("Float16 overflow in test SR cache")
                output[start:end] = block
                if end % 256 == 0 or end == 24188:
                    target.flush()
                    target.attrs["completed_rows"] = end
                    target.flush()
                if end % 4096 < args.batch_size or end == 24188:
                    print("NINECH_TEST_SR_CACHE_PROGRESS", end, flush=True)
            if int(target.attrs["completed_rows"]) != 24188:
                raise ValueError("Incomplete test SR cache")
    if sha256_file(test_path) != source_hash:
        raise ValueError("Test source changed during SR cache build")
    manifest = {**identity, "complete": True, "completed_rows": 24188,
                "gpu": torch.cuda.get_device_name(),
                "elapsed_seconds": time.monotonic() - started,
                "cache_h5_sha256": sha256_file(args.output_h5),
                "cache_h5_bytes": args.output_h5.stat().st_size}
    path = args.output_h5.with_suffix(".json")
    if path.exists():
        raise FileExistsError(path)
    save_json(manifest, path)
    print("NINECH_TEST_SR_CACHE_OK", path, flush=True)


if __name__ == "__main__":
    main()
