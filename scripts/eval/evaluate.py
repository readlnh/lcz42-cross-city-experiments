"""Optional CPU evaluation of an ensemble mean against user-supplied test labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lcz_ensemble.config import FAMILIES
from lcz_ensemble.metrics import classification_metrics
from scripts.eval.ensemble_scores import load_scores

ROOT = Path(__file__).resolve().parents[2]
HISTORICAL_FILES = {"densenet": "densenet_official_test.json", "dino_multichannel": "dinov3_official_test.json"}
EXPECTED_ROWS = 24188


def load_labels(path: Path, expected_rows: int) -> np.ndarray:
    """Require explicit canonical row/class IDs; never infer or silently reorder labels."""
    if path.suffix.lower() != ".npz":
        raise ValueError("Labels must be an NPZ with labels, row_index_0_based, and class_id_0_based")
    with np.load(path, allow_pickle=False) as data:
        required = {"labels", "row_index_0_based", "class_id_0_based"}
        if not required <= set(data.files):
            raise ValueError("Label NPZ requires labels, row_index_0_based, and class_id_0_based")
        rows, classes = data["row_index_0_based"], data["class_id_0_based"]
        if (rows.shape != (expected_rows,) or not np.issubdtype(rows.dtype, np.integer)
                or not np.array_equal(rows, np.arange(expected_rows))):
            raise ValueError("Label row IDs must be integer testing.h5 indices 0..N-1 in canonical order")
        if (classes.shape != (17,) or not np.issubdtype(classes.dtype, np.integer)
                or not np.array_equal(classes, np.arange(17))):
            raise ValueError("Label class IDs must be integers 0..16 in canonical order")
        labels = data["labels"]
        if labels.shape == (expected_rows,):
            if not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, np.arange(17)).all():
                raise ValueError("Label vector must contain integer, zero-based class IDs 0..16")
            return labels.astype(np.int64)
        if labels.shape == (expected_rows, 17):
            if not np.isin(labels, (0, 1)).all() or not (labels.sum(axis=1) == 1).all():
                raise ValueError("One-hot labels must have exactly one 1 per row and zeros elsewhere")
            return labels.argmax(axis=1)
        raise ValueError("Labels must have shape (N,) or (N,17), without automatic transposition")


def evaluate(family: str, scores_path: Path, labels_path: Path, *, expected_rows: int = EXPECTED_ROWS) -> dict:
    """Compute fixed-17-class metrics; the supplied family chooses the reference only."""
    if family not in FAMILIES:
        raise ValueError("Unknown ensemble family")
    if scores_path.suffix.lower() != ".mat":
        raise ValueError("Use the MAT ensemble mean with explicit row/class IDs; TXT cannot verify alignment")
    scores = load_scores(scores_path, expected_rows)
    labels = load_labels(labels_path, expected_rows)
    measured = classification_metrics(labels, scores.argmax(axis=1))
    metrics = {name: measured[name] for name in ("accuracy", "macro_f1")}
    relative = Path("results/recorded") / HISTORICAL_FILES[family]
    reference = json.loads((ROOT / relative).read_text())
    historical = {name: reference["metrics"][name] for name in metrics}
    comparable = expected_rows == reference["test_samples"] and reference["classes"] == 17
    return {
        "family": family, "rows": expected_rows, "classes": 17,
        "metrics": metrics,
        "historical": {"source": relative.as_posix(), "rows": reference["test_samples"], "metrics": historical},
        "difference_percentage_points": {name: 100 * (metrics[name] - historical[name]) for name in metrics}
        if comparable else None,
        "alignment": {"row_order": "testing.h5 indices 0..N-1", "class_order": "0..16",
                      "checked": "explicit IDs in both files; underlying label provenance is user-supplied"},
        "metric_definition": {"prediction": "argmax of supplied ensemble probabilities",
                              "macro_f1": "unweighted mean over all 17 classes; zero_division=0"},
        "comparison_scope": "Historical differences are descriptive, not a pass/fail reproduction guarantee. "
                            "The user must supply the matching family predictions and the same test-set labels.",
    }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--scores", type=Path, required=True, help="Exported ensemble_mean_scores.mat")
    parser.add_argument("--labels", type=Path, required=True, help="User-supplied, row/class-indexed NPZ labels")
    parser.add_argument("--output", type=Path, help="Optional new JSON report; otherwise print only")


def run(args: argparse.Namespace) -> None:
    if args.output is not None and args.output.exists():
        raise FileExistsError("Choose a new evaluation report path; existing files are not overwritten")
    report = evaluate(args.family, args.scores, args.labels)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            output.write(rendered)
    print(rendered, end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
