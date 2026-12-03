"""Recreate the published City-Dev row partition from frozen city groups.

This verifies the original training files and reconstructs row membership;
it does not search for a new or better split.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from lcz_ensemble.dataset import infer_num_samples, infer_sample_axis, labels_to_class
from lcz_ensemble.protocol import find_city_dataset, load_split_artifact
from lcz_ensemble.validation import validate_training_data


def partition_by_cities(cities: np.ndarray, frozen_groups: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """Assign each row using only its audited city, with full disjoint coverage."""
    train_cities, dev_cities = (set(frozen_groups[key]) for key in ("train", "dev"))
    if train_cities & dev_cities or set(cities.tolist()) != train_cities | dev_cities:
        raise ValueError("Frozen city groups overlap or omit a source city")
    rows = {key: np.flatnonzero(np.isin(cities, list(group)))
            for key, group in (("train", train_cities), ("dev", dev_cities))}
    if not np.array_equal(np.sort(np.concatenate(tuple(rows.values()))), np.arange(len(cities))):
        raise ValueError("City partition overlaps or omits source rows")
    return rows


def export_validation_h5(source_path: Path, output_path: Path, indices: np.ndarray,
                         *, split_id: str, source_url: str, source_license_url: str,
                         batch_size: int = 256) -> None:
    """Copy raw City-Dev dev rows; preserve values, labels, and original row order."""
    if not source_url.strip() or not source_license_url.strip():
        raise ValueError("Explicit source and license URLs are required for local data export")
    indices = np.asarray(indices)
    if (indices.ndim != 1 or not len(indices) or not np.issubdtype(indices.dtype, np.integer)
            or (np.diff(indices) <= 0).any() or batch_size < 1):
        raise ValueError("Expected sorted unique validation row IDs and a positive batch size")
    temporary = output_path.with_name(output_path.name + ".partial")
    if output_path.exists() or temporary.exists():
        raise FileExistsError("Choose an unused validation output path (including .partial)")
    with h5py.File(source_path, "r") as source:
        count = infer_num_samples(source["sen2"])
        if infer_num_samples(source["sen1"]) != count or indices[0] < 0 or indices[-1] >= count:
            raise ValueError("Invalid source row counts or validation indices")
        axes = {name: infer_sample_axis(source[name]) for name in ("sen1", "sen2")}
        for name, channels in (("sen1", 8), ("sen2", 10)):
            expected = (count, 32, 32, channels) if axes[name] == 0 else (channels, 32, 32, count)
            if source[name].shape != expected:
                raise ValueError(f"Unsupported {name} layout")
        label = source["label"]
        if label.shape == (count,):
            label_shape, label_axis = (len(indices),), 0
        elif label.shape == (count, 17):
            label_shape, label_axis = (len(indices), 17), 0
        elif label.shape == (17, count):
            label_shape, label_axis = (len(indices), 17), 1
        else:
            raise ValueError("Unsupported source label layout")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_handle = h5py.File(temporary, "x")
        try:
            with temporary_handle as target:
                # Preserve supplied upstream notices rather than replacing them with MIT.
                for name, value in source.attrs.items():
                    notices = ("license", "copyright", "attribution", "citation", "disclaimer",
                               "author", "creator", "rights", "credit", "notice")
                    if any(term in name.lower() for term in notices):
                        target.attrs[name] = value
                target.attrs.update({
                    "complete": False, "source_file": "training.h5", "split": "City-Dev dev",
                    "split_id": split_id, "official_validation": False,
                    "export_source_url": source_url,
                    "export_source_license_url": source_license_url,
                    "export_license_metadata": "User-supplied; not a redistribution authorization",
                    "export_source_attribution": ("So2Sat LCZ42, Zhu et al. (2020), "
                                                  "Technical University of Munich and DLR"),
                    "source_publication_doi": "10.1109/MGRS.2020.2964708",
                    "changes": "Training-row subset; N-first output layout; raw sensor values and labels unchanged",
                })
                for name, channels in (("sen1", 8), ("sen2", 10)):
                    dataset = target.create_dataset(name, shape=(len(indices), 32, 32, channels),
                                                    dtype=source[name].dtype, chunks=True)
                    for key, value in source[name].attrs.items():
                        dataset.attrs[key] = value
                labels = target.create_dataset("label", shape=label_shape, dtype=label.dtype, chunks=True)
                for key, value in label.attrs.items():
                    labels.attrs[key] = value
                target.create_dataset("row_index_0_based", data=indices.astype(np.int64))
                for start in range(0, len(indices), batch_size):
                    stop = min(start + batch_size, len(indices))
                    rows = indices[start:stop]
                    for name in ("sen1", "sen2"):
                        if axes[name] == 0:
                            block = source[name][rows, ...]
                        else:
                            block = source[name][..., rows].transpose(3, 1, 2, 0)
                        target[name][start:stop] = block
                    labels[start:stop] = label[rows] if label_axis == 0 else label[:, rows].T
                target.attrs["complete"] = True
            if output_path.exists():
                raise FileExistsError(output_path)
            temporary.rename(output_path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--frozen-split", type=Path,
                        default=Path("configs/citydev/citydev_split.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-h5", type=Path,
                        help="Optionally export raw City-Dev dev sensors/labels, not official validation.h5")
    parser.add_argument("--source-url", help="Actual dataset release URL; required with --validation-h5")
    parser.add_argument("--source-license-url",
                        help="License URL for that source; required with --validation-h5, not verified by the script")
    parser.add_argument("--batch-size", type=int, default=256, help="Rows per optional HDF5 copy batch")

    args = parser.parse_args()
    if args.validation_h5 is not None:
        if not (args.source_url and args.source_url.strip()
                and args.source_license_url and args.source_license_url.strip()):
            parser.error("--validation-h5 requires --source-url and --source-license-url")
    elif args.source_url is not None or args.source_license_url is not None:
        parser.error("Source metadata arguments apply only with --validation-h5")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    if args.validation_h5 is not None:
        if args.validation_h5.resolve() in {args.output.resolve(), (args.data_dir / "training.h5").resolve(),
                                            (args.data_dir / "training_geo.h5").resolve()}:
            raise ValueError("Validation output must differ from the split record and source files")
        if args.validation_h5.exists():
            raise FileExistsError(args.validation_h5)
    frozen = load_split_artifact(args.frozen_split)
    if (frozen["schema"] != "lcz42_city_dev_v2" or set(frozen["splits"]) != {"train", "dev"}
            or frozen["official_validation_used"] or frozen["official_test_used"]):
        raise ValueError("Expected the published training.h5-only City-Dev split")
    for name in frozen["input_sha256"]:
        if name not in {"training.h5", "training_geo.h5"}:
            raise ValueError("Unexpected source in the frozen split")

    n = sum(frozen["sample_counts"].values())
    validate_training_data(args.data_dir, rows=n)
    with h5py.File(args.data_dir / "training_geo.h5", "r") as geo:
        _, cities = find_city_dataset(geo, n, "/city")
    rows = partition_by_cities(cities, frozen["cities"])
    with h5py.File(args.data_dir / "training.h5", "r") as training:
        labels = labels_to_class(training["label"][()])
    if len(labels) != n:
        raise ValueError("Training labels and city metadata have different row counts")
    for key in ("train", "dev"):
        if (len(rows[key]) != frozen["sample_counts"][key]
                or not np.array_equal(rows[key], frozen["splits"][key])
                or np.bincount(labels[rows[key]], minlength=17).tolist()
                    != frozen["class_counts_zero_based"][key]):
            raise ValueError(f"Reconstructed {key} rows or labels differ from the frozen split")
    if args.validation_h5 is not None:
        export_validation_h5(args.data_dir / "training.h5", args.validation_h5, rows["dev"],
                             split_id=frozen["split_sha256"], source_url=args.source_url,
                             source_license_url=args.source_license_url, batch_size=args.batch_size)
        print("CITY_DEV_VALIDATION_EXPORTED", args.validation_h5, len(rows["dev"]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(args.frozen_split.read_bytes())
    print("CITY_DEV_SPLIT_RECREATED", frozen["split_sha256"],
          frozen["sample_counts"], flush=True)


if __name__ == "__main__":
    main()
