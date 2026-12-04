"""Optional CPU evaluation of an ensemble mean against user-supplied test labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from lcz_ensemble.config import FAMILIES
from lcz_ensemble.metrics import classification_metrics
from scripts.eval.ensemble_scores import load_scores

ROOT = Path(__file__).resolve().parents[2]
HISTORICAL_FILES = {"densenet": "densenet_official_test.json", "dino_multichannel": "dinov3_official_test.json"}
EXPECTED_ROWS = 24188


def check_ids(values: np.ndarray, count: int, name: str) -> None:
    if (values.shape != (count,) or not np.issubdtype(values.dtype, np.integer)
            or not np.array_equal(values, np.arange(count))):
        raise ValueError(f"{name} must be integer IDs 0..{count - 1} in canonical order")


def decode_labels(labels: np.ndarray, expected_rows: int) -> np.ndarray:
    if labels.shape == (expected_rows,):
        if not np.issubdtype(labels.dtype, np.integer) or not np.isin(labels, np.arange(17)).all():
            raise ValueError("Label vector must contain integer, zero-based class IDs 0..16")
        return labels.astype(np.int64)
    if labels.shape == (expected_rows, 17):
        if not np.isin(labels, (0, 1)).all() or not (labels.sum(axis=1) == 1).all():
            raise ValueError("One-hot labels must have exactly one 1 per row and zeros elsewhere")
        return labels.argmax(axis=1)
    raise ValueError("Labels must have shape (N,) or (N,17)")


def load_labels(path: Path, expected_rows: int) -> np.ndarray:
    """Use official H5 label order directly; NPZ requires explicit row/class IDs."""
    suffix = path.suffix.lower()
    if suffix in (".h5", ".hdf5"):
        with h5py.File(path, "r") as data:
            if "label" not in data or not isinstance(data["label"], h5py.Dataset):
                raise ValueError("H5 has no label dataset; use a labeled testing.h5 or an indexed NPZ")
            dataset = data["label"]
            if dataset.shape not in ((expected_rows,), (expected_rows, 17), (17, expected_rows)):
                raise ValueError("H5 label must contain N test rows: shape (N,), (N,17), or (17,N)")
            # Official files need no added metadata; honor explicit IDs if supplied.
            for key, count in (("row_index_0_based", expected_rows), ("class_id_0_based", 17)):
                if key in data:
                    if not isinstance(data[key], h5py.Dataset):
                        raise ValueError(f"H5 {key} must be a dataset")
                    check_ids(data[key][()], count, key)
            labels = dataset[()]
            if labels.shape == (17, expected_rows) and expected_rows != 17:
                labels = labels.T  # Class-first layout; retain the sample-axis order.
            return decode_labels(labels, expected_rows)
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            required = {"labels", "row_index_0_based", "class_id_0_based"}
            if not required <= set(data.files):
                raise ValueError("Label NPZ requires labels, row_index_0_based, and class_id_0_based")
            check_ids(data["row_index_0_based"], expected_rows, "row_index_0_based")
            check_ids(data["class_id_0_based"], 17, "class_id_0_based")
            return decode_labels(data["labels"], expected_rows)
    raise ValueError("Labels must be an official testing.h5/.hdf5 or a row/class-indexed NPZ")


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
                      "label_format": "H5" if labels_path.suffix.lower() in (".h5", ".hdf5") else "NPZ",
                      "checked": ("prediction IDs and H5 label count/encoding; optional H5 IDs checked when present; "
                                  "official file row/class order assumed"
                                  if labels_path.suffix.lower() in (".h5", ".hdf5") else
                                  "explicit IDs in both files; underlying label provenance is user-supplied")},
        "metric_definition": {"prediction": "argmax of supplied ensemble probabilities",
                              "macro_f1": "unweighted mean over all 17 classes; zero_division=0"},
        "comparison_scope": "Historical differences are descriptive, not a pass/fail reproduction guarantee. "
                            "The user must supply the matching family predictions and the same test-set labels.",
    }


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--scores", type=Path, required=True, help="Exported ensemble_mean_scores.mat")
    parser.add_argument("--labels", type=Path, required=True,
                        help="Official testing.h5 containing label, or optional row/class-indexed NPZ labels")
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
