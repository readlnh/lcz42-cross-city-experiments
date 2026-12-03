"""Check the two recorded final-ensemble results without running models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lcz_ensemble.config import load_config


def verify(root: Path) -> dict[str, object]:
    result_dir = root / "results/recorded"
    sources = json.loads((result_dir / "SOURCES.json").read_text())
    if sources["schema"] != "lcz42-recorded-result-sources-v1":
        raise ValueError("Unknown result-source manifest schema")
    files = {}
    for item in sources["items"]:
        relative = Path(item["file"])
        if relative.is_absolute() or ".." in relative.parts or relative.parent != Path("results/recorded"):
            raise ValueError(f"Invalid result path: {relative}")
        if relative.name in files:
            raise ValueError("Duplicate result record")
        files[relative.name] = json.loads((root / relative).read_text())
    if set(files) != {"densenet_official_test.json", "dinov3_official_test.json"}:
        raise ValueError("Expected only the two final-ensemble evaluation records")
    official = {}
    for name, key, filename in (
        ("DenseNet201", "densenet", "densenet_official_test.json"),
        ("DINOv3", "dino_multichannel", "dinov3_official_test.json"),
    ):
        family = load_config(key, root / "configs")
        members = [m["id"] for m in family["members"]]
        record = files[filename]
        if record["test_samples"] != 24188 or record["classes"] != 17 or not record["complete"]:
            raise ValueError(f"{name}: incomplete official evaluation record")
        if record["official_test_used_for_selection"] or record["official_validation_used"]:
            raise ValueError(f"{name}: official labels entered selection")
        if record["selection_or_fusion_changed"]:
            raise ValueError(f"{name}: selection or fusion changed after evaluation")
        if "members" in record and record["members"] != members:
            raise ValueError(f"{name}: evaluation member list differs from the final recipe")
        official[name] = record["metrics"]
    if files["densenet_official_test.json"]["label_sha256"] != files["dinov3_official_test.json"]["label_sha256"]:
        raise ValueError("Official evaluation label vectors do not match")
    return {"verified_source_files": len(files), "official_metrics": official}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    print(json.dumps(verify(args.root), indent=2))


if __name__ == "__main__":
    main()
