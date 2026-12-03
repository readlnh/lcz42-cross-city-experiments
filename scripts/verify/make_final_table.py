"""Render the two final family results from frozen selections and evaluation records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lcz_ensemble.config import load_config
from scripts.verify.verify_recorded_results import verify

ROOT = Path(__file__).resolve().parents[2]


def render(root: Path) -> str:
    verify(root)
    records = {
        "DenseNet201": json.loads((root / "results/recorded/densenet_official_test.json").read_text()),
        "DINOv3": json.loads((root / "results/recorded/dinov3_official_test.json").read_text()),
    }
    rows = [
        "| Family | Members | City-Dev accuracy | City-Dev macro-F1 | "
        "Official test accuracy | Official test macro-F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, key in (("DenseNet201", "densenet"), ("DINOv3", "dino_multichannel")):
        family = load_config(key, root / "configs")
        record = records[name]
        rows.append(
            f"| {name} | {len(family['members'])} | {family['recorded_citydev']['accuracy']:.4f} | "
            f"{family['recorded_citydev']['macro_f1']:.4f} | {record['metrics']['accuracy']:.4f} | "
            f"{record['metrics']['macro_f1']:.4f} |"
        )
    rows += [
        "",
        "City-Dev: 77,966 rows from the training-set city split. Official test: 24,188 rows; descriptive evaluation",
        "after each family's ten members and fusion rule were frozen. "
        "Both family predictions use equal probability means.",
    ]
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write Markdown to this file; otherwise print it")
    args = parser.parse_args()
    table = render(ROOT)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table)
        print(args.output)
    else:
        print(table, end="")


if __name__ == "__main__":
    main()
