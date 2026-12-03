"""Load SEN2SRLite from the supplied source checkout and six model files."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

WEIGHT_FILES = (
    "sr_model.safetensor", "sr_hard_constraint.safetensor", "f2_model.safetensor",
    "f2_hard_constraint.safetensor", "model.safetensor", "hard_constraint.safetensor",
)


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import official SR source: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_sen2sr_lite_main(source_root: str | Path, weights_root: str | Path,
                          device: str | torch.device = "cpu") -> torch.nn.Module:
    """Return the official three-stage, ten-output-band SEN2SRLite main model."""
    from safetensors.torch import load_file

    source_root, weights_root = Path(source_root), Path(weights_root)
    cnn = _module(source_root / "models/opensr_baseline/cnn.py", "sr_cnn")
    tricks = _module(source_root / "models/tricks.py", "sr_tricks")
    nonreference = _module(source_root / "nonreference.py", "sr_nonreference")
    referencex2 = _module(source_root / "referencex2.py", "sr_referencex2")
    referencex4 = _module(source_root / "referencex4.py", "sr_referencex4")
    device = torch.device(device)

    def model(in_channels: int, out_channels: int, upscale: int, filename: str):
        net = cnn.CNNSR(in_channels, out_channels, 24, upscale, True, False, 6)
        net.load_state_dict(load_file(str(weights_root / filename)))
        return net.to(device).eval()

    def constraint(filename: str, bands="all"):
        mask = load_file(str(weights_root / filename))["weights"].to(device)
        return tricks.HardConstraint(low_pass_mask=mask, bands=bands, device=device).eval()

    rgbn = nonreference.srmodel(model(4, 4, 4, "sr_model.safetensor"),
                               constraint("sr_hard_constraint.safetensor"), device=device)
    rswir_10m = referencex2.srmodel(model(10, 6, 1, "f2_model.safetensor"),
                                    constraint("f2_hard_constraint.safetensor", list(range(6))),
                                    device=device)
    rswir_2_5m = model(10, 6, 1, "model.safetensor")
    fusion_constraint = constraint("hard_constraint.safetensor", list(range(6)))
    final = referencex4.srmodel(rgbn, rswir_10m, rswir_2_5m, fusion_constraint,
                                device=device).to(device).eval()
    for parameter in final.parameters():
        parameter.requires_grad_(False)
    return final
