"""Local GPU portability without relaxing the frozen recipe or checkpoint audits."""

import json
import math

import pytest

from lcz_ensemble import runtime
from lcz_ensemble.protocol import sha256_file
from scripts.eval.densenet import validate_run


@pytest.mark.parametrize("name", ["NVIDIA GeForce RTX 3090", "NVIDIA H100", "NVIDIA A40"])
def test_cuda_accepts_capable_devices_by_capability(monkeypatch, name):
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "get_device_name", lambda: name)
    monkeypatch.setattr(runtime.torch.cuda, "get_device_capability", lambda: (8, 6))
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    assert runtime.require_cuda(bfloat16=True) == name
    assert runtime.os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


def test_cuda_rejects_cpu_with_actionable_message(monkeypatch):
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA-enabled PyTorch"):
        runtime.require_cuda()


def test_bfloat16_requirement_preserves_precision_but_cache_can_use_older_gpu(monkeypatch):
    monkeypatch.setattr(runtime.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runtime.torch.cuda, "get_device_name", lambda: "NVIDIA T4")
    monkeypatch.setattr(runtime.torch.cuda, "get_device_capability", lambda: (7, 5))
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with pytest.raises(RuntimeError, match="native bfloat16"):
        runtime.require_cuda(bfloat16=True)
    assert runtime.require_cuda() == "NVIDIA T4"
    assert runtime.os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"


@pytest.mark.parametrize("gpu", ["NVIDIA GeForce RTX 3090", "NVIDIA A40"])
def test_export_audit_accepts_other_gpu_and_still_rejects_incomplete_run(tmp_path, gpu):
    candidate = {"id": "c01"}
    member = {"candidate": candidate, "epoch": 1}
    freeze = {"freeze_sha256": "test-freeze"}
    directory = tmp_path / "c01"
    directory.mkdir()
    checkpoint = directory / "final.pt"
    checkpoint.write_bytes(b"audit fixture, not model weights")
    steps = math.ceil(352366 / 128)
    results = {
        "candidate_id": "c01", "completed": True, "freeze_sha256": "test-freeze",
        "epochs_completed": 1, "target_epoch": 1, "optimizer_steps": steps,
        "final_checkpoint_sha256": sha256_file(checkpoint),
    }
    provenance = {
        "candidate": candidate, "selected_citydev_epoch": 1, "freeze_sha256": "test-freeze",
        "official_validation_loaded": False, "official_test_loaded": False,
        "engineering_smoke": False, "gpu": gpu,
    }
    history = [{"epoch": 1, "train": {"samples": 352366}, "optimizer_steps": steps}]
    for name, data in (("results", results), ("config", provenance), ("history", history)):
        (directory / f"{name}.json").write_text(json.dumps(data))
    assert validate_run(tmp_path, freeze, member) == checkpoint
    results["completed"] = False
    (directory / "results.json").write_text(json.dumps(results))
    with pytest.raises(ValueError, match="Incomplete or inconsistent full-training run"):
        validate_run(tmp_path, freeze, member)
