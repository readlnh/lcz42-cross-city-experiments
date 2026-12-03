"""Prepare one ensemble run from its single published configuration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lcz_ensemble.config import FAMILIES, load_config, write_run_records
from lcz_ensemble.protocol import load_split_artifact, sha256_file
from lcz_ensemble.records import read_record, record_with_id
from lcz_ensemble.utils import save_json
from lcz_ensemble.validation import git_revision, validate_normalization, validate_sr_cache, validate_training_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sr-cache-h5", type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    config = load_config(args.family)
    cache = None
    if args.family == "densenet":
        if args.sr_cache_h5 is None:
            parser.error("DenseNet requires --sr-cache-h5")
        cache = json.loads(args.sr_cache_h5.with_suffix(".json").read_text())
        validate_training_data(args.data_dir)
        validate_sr_cache(args.sr_cache_h5, cache, args.data_dir / "training.h5")
    write_run_records(config, args.output_dir)
    validate_normalization(args.output_dir / "normalization.json")
    if cache is not None:
        run = args.output_dir
        split = load_split_artifact(run / "training_rows.json")
        selection = read_record(run / "members.json", "selection_sha256")
        freeze = record_with_id({
            "release_schema": "lcz42-public-densenet-freeze-v1",
            "stage": "densenet_final_full_training",
            "commit": git_revision(Path(__file__).resolve().parents[2]),
            "config": config["training"], "members": selection["selected_models"],
            "selection_file_sha256": sha256_file(run / "members.json"),
            "input_hashes": {"training.h5": sha256_file(args.data_dir / "training.h5")},
            "training_samples": 352366, "full_split_sha256": split["split_sha256"],
            "normalization_sha256": sha256_file(run / "normalization.json"),
            "sr_training_cache_sha256": cache["cache_h5_sha256"],
            "sr_weights_sha256": cache["sr_weights_sha256"],
            "official_validation_loaded": False, "official_test_loaded": False,
            "official_test_authorized_after_training": True,
        }, "freeze_sha256")
        save_json(cache, run / "sr_training_cache.json")
        save_json(freeze, run / "run.json")
    print("ENSEMBLE_RUN_READY", args.family, args.output_dir)


if __name__ == "__main__":
    main()
