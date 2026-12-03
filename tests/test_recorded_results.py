"""Check that the release's frozen decisions still match the recorded result sources."""

from pathlib import Path

import pytest

from scripts.verify.make_final_table import render
from scripts.verify.verify_recorded_results import verify

ROOT = Path(__file__).resolve().parents[1]


def test_recorded_sources_reconcile_with_frozen_selection() -> None:
    result = verify(ROOT)
    assert result["verified_source_files"] == 2
    assert set(result["official_metrics"]) == {"DenseNet201", "DINOv3"}
    table = render(ROOT)
    assert "| DenseNet201 | 10 | 0.7318 | 0.6374 | 0.6910 | 0.5744 |" in table
    assert "| DINOv3 | 10 | 0.7228 | 0.6075 | 0.7458 | 0.6435 |" in table


def test_modified_recorded_source_is_rejected(tmp_path: Path) -> None:
    import json
    import shutil

    shutil.copytree(ROOT / "results", tmp_path / "results")
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    target = tmp_path / "results/recorded/dinov3_official_test.json"
    record = json.loads(target.read_text())
    target.write_text(json.dumps(record, indent=4))
    assert verify(tmp_path)["verified_source_files"] == 2
    record["complete"] = False
    target.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="incomplete official evaluation"):
        verify(tmp_path)
