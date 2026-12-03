"""Build the frozen ten-member probability ensembles without reading labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from lcz_ensemble.config import CONFIG_DIR, FAMILIES, load_config


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_scores(path: Path, expected_rows: int) -> np.ndarray:
    if path.suffix == ".mat":
        data = loadmat(path)
        if "scores" not in data:
            raise ValueError(f"Missing 'scores' array: {path}")
        if ("row_index_0_based" not in data or "class_id_0_based" not in data
                or not np.array_equal(data["row_index_0_based"].ravel(), np.arange(expected_rows))
                or not np.array_equal(data["class_id_0_based"].ravel(), np.arange(17))):
            raise ValueError(f"MAT row/class order differs: {path}")
        scores = np.asarray(data["scores"], dtype=np.float64)
    elif path.suffix == ".txt":
        scores = np.loadtxt(path, dtype=np.float64, ndmin=2)
    else:
        raise ValueError(f"Expected MAT or TXT probabilities: {path}")
    if (scores.shape != (expected_rows, 17)
            or not np.isfinite(scores).all()
            or (scores < 0).any()
            or not np.allclose(scores.sum(axis=1), 1.0, atol=1e-5)):
        raise ValueError(f"Invalid {expected_rows} x 17 probabilities: {path}")
    return scores


def average_members(files: list[Path], expected_rows: int) -> np.ndarray:
    if len(files) != 10:
        raise ValueError("A family ensemble must contain exactly ten members")
    total = np.zeros((expected_rows, 17), dtype=np.float64)
    for path in files:
        total += load_scores(path, expected_rows)
    return total / 10.0


def write_scores(output_prefix: Path, scores: np.ndarray, provenance: dict) -> None:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    mat = output_prefix.with_suffix(".mat")
    txt = output_prefix.with_suffix(".txt")
    metadata = output_prefix.with_suffix(".json")
    if any(path.exists() for path in (mat, txt, metadata)):
        raise FileExistsError(f"Output prefix already exists: {output_prefix}")
    savemat(mat, {"scores": scores, "row_index_0_based": np.arange(len(scores)),
                  "class_id_0_based": np.arange(17)}, do_compression=True)
    np.savetxt(txt, scores, fmt="%.12g")
    if not np.allclose(loadmat(mat)["scores"], np.loadtxt(txt, ndmin=2), atol=1e-9):
        raise ValueError("MAT/TXT round trip mismatch")
    provenance["outputs_sha256"] = {mat.name: _sha256(mat), txt.name: _sha256(txt)}
    metadata.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--scores-dir", type=Path, required=True)
    parser.add_argument("--extension", choices=("mat", "txt"), default="mat")
    parser.add_argument("--expected-rows", type=int, default=24188)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.family)
    members = [member["id"] for member in config["members"]]
    if len(members) != 10 or len(set(members)) != 10:
        raise ValueError("Expected ten unique frozen members")
    files = [args.scores_dir / f"{member}_scores.{args.extension}" for member in members]
    scores = average_members(files, args.expected_rows)
    write_scores(args.output_prefix, scores, {
        "family": args.family, "members": members,
        "fusion": "equal_mean_of_ten_17_class_softmax",
        "config_sha256": _sha256(CONFIG_DIR / f"{args.family}.json"),
        "inputs_sha256": {path.name: _sha256(path) for path in files},
        "rows": args.expected_rows, "classes": 17,
        "official_test_labels_read": False,
    })


if __name__ == "__main__":
    main()
