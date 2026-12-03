"""Local CUDA capability checks, independent of GPU names and job schedulers."""

from __future__ import annotations

import argparse
import json
import os

import torch


def require_cuda(*, bfloat16: bool = False) -> str:
    """Validate the selected local CUDA device and return its recorded name."""
    # Deterministic CUDA linear algebra must be configured before CUDA use.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "This stage requires a CUDA-enabled PyTorch installation and an NVIDIA GPU. "
            "Record verification and probability fusion can run on CPU."
        )
    name = torch.cuda.get_device_name()
    if bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError(
            f"GPU {name} lacks native bfloat16 support required by the frozen recipe "
            "(CUDA compute capability 8.0 or newer)."
        )
    return name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--require-bfloat16", action="store_true")
    args = parser.parse_args()
    if args.require_cuda or args.require_bfloat16:
        require_cuda(bfloat16=args.require_bfloat16)
    available = torch.cuda.is_available()
    print(json.dumps({
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cuda_available": available,
        "gpu": torch.cuda.get_device_name() if available else None,
        "native_bfloat16": available and torch.cuda.get_device_capability()[0] >= 8,
    }, indent=2))


if __name__ == "__main__":
    main()
