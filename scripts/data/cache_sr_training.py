"""Cache frozen SEN2SRLite output for training.h5 only, with resumable writes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from lcz_ensemble.protocol import sha256_file
from lcz_ensemble.runtime import require_cuda
from lcz_ensemble.sen2sr_lite_loader import load_sen2sr_lite_main
from lcz_ensemble.sr_input import _reflect_to_128
from lcz_ensemble.validation import require_same_run, sr_weight_identity


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--training-h5", type=Path, required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--weights-root", type=Path, required=True)
    p.add_argument("--output-h5", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--output-size", type=int, default=64)

    args = p.parse_args()
    if args.batch_size < 1 or args.batch_size > 16 or args.output_size != 64:
        raise ValueError("Frozen cache protocol requires batch <=16 and 64x64 output")
    require_cuda()
    torch.set_num_threads(4)
    source_hash = sha256_file(args.training_h5)
    actual_weights = sr_weight_identity(args.weights_root)
    identity = {
        "scope": "training.h5_only",
        "source_h5_sha256": source_hash,
        "sr_weights_sha256": actual_weights,
        "output_shape": [352366, 64, 64, 10],
        "dtype": "float16",
        "input_bands": ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"],
        "method": "reflect32_to128__sen2srlite_x4__center128__bilinear64",
        "official_validation_loaded": False,
        "official_test_loaded": False,
    }
    identity_json = json.dumps(identity, sort_keys=True)
    args.output_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.training_h5, "r") as source:
        images = source["sen2"]
        if images.shape != (352366, 32, 32, 10):
            raise ValueError(f"Unexpected training S2 shape: {images.shape}")
        with h5py.File(args.output_h5, "a", libver="latest") as target:
            if "sr_sen2" not in target:
                target.create_dataset("sr_sen2", shape=(352366, 64, 64, 10),
                                      chunks=(16, 64, 64, 10), dtype="float16")
                target.attrs["identity_json"] = identity_json
                target.attrs["completed_rows"] = 0
                target.flush()
            else:
                require_same_run(json.loads(target.attrs["identity_json"]), identity)
            output = target["sr_sen2"]
            if output.shape != (352366, 64, 64, 10) or output.dtype != np.float16:
                raise ValueError("Existing SR cache schema differs")
            completed = int(target.attrs["completed_rows"])
            if completed < 0 or completed > len(images):
                raise ValueError("Invalid cache progress")
            model = load_sen2sr_lite_main(args.source_root, args.weights_root, "cuda")
            began = time.monotonic()
            for start in range(completed, len(images), args.batch_size):
                end = min(start + args.batch_size, len(images))
                raw = torch.from_numpy(np.asarray(images[start:end], dtype=np.float32)
                                       .transpose(0, 3, 1, 2)).cuda()
                with torch.inference_mode():
                    sr = model(_reflect_to_128(raw))
                    if sr.shape != (end - start, 10, 512, 512):
                        raise ValueError(f"Unexpected SR shape at row {start}: {sr.shape}")
                    center = sr[..., 192:320, 192:320]
                    small = F.interpolate(center, size=(64, 64), mode="bilinear",
                                          align_corners=False, antialias=True)
                    if not torch.isfinite(small).all():
                        raise ValueError(f"Nonfinite SR output at row {start}")
                    block = small.permute(0, 2, 3, 1).cpu().numpy().astype(np.float16)
                    if not np.isfinite(block).all():
                        raise ValueError(f"Float16 overflow in SR output at row {start}")
                output[start:end] = block
                if end % 256 == 0 or end == len(images):
                    target.flush()
                    target.attrs["completed_rows"] = end
                    target.flush()
                if end % 4096 < args.batch_size or end == len(images):
                    print(f"CACHE_PROGRESS {end}/{len(images)} elapsed={time.monotonic()-began:.1f}s",
                          flush=True)
            if int(target.attrs["completed_rows"]) != len(images):
                raise RuntimeError("Cache incomplete")
    manifest_path = args.output_h5.with_suffix(".json")
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    result = {**identity, "complete": True, "completed_rows": 352366,
              "gpu": torch.cuda.get_device_name(), "elapsed_seconds": time.monotonic() - began,
              "cache_h5_sha256": sha256_file(args.output_h5),
              "cache_h5_bytes": args.output_h5.stat().st_size}
    if sha256_file(args.training_h5) != source_hash:
        raise RuntimeError("Training source changed during cache construction")
    manifest_path.write_text(json.dumps(result, indent=2) + "\n")
    print("SR_CACHE_COMPLETE", manifest_path, flush=True)


if __name__ == "__main__":
    main()
