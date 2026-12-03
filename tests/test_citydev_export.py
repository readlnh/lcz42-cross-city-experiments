"""CPU-only extraction checks using small synthetic arrays, not LCZ42 experiments."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from scripts.data.recreate_citydev_split import export_validation_h5

SOURCE_METADATA = {"source_url": "https://example.org/dataset/v4.2",
                   "source_license_url": "https://creativecommons.org/licenses/by-sa/4.0/"}


def make_source(path: Path, layout: str):
    n = 40
    first = np.arange(n * 32 * 32 * 8, dtype=np.float32).reshape(n, 32, 32, 8)
    second = np.arange(n * 32 * 32 * 10, dtype=np.int16).reshape(n, 32, 32, 10)
    labels = np.eye(17, dtype=np.uint8)[np.arange(n) % 17]
    with h5py.File(path, "w") as source:
        source.create_dataset("sen1", data=first if layout == "first" else first.transpose(3, 1, 2, 0))
        source.create_dataset("sen2", data=second if layout == "first" else second.transpose(3, 1, 2, 0))
        source.create_dataset("label", data=labels if layout == "first" else labels.T)
        source.attrs["copyright_notice"] = "upstream fixture notice"
        source.attrs["creator"] = "upstream fixture creator"
        source.attrs["source_license_url"] = "upstream license notice"
        source["sen1"].attrs["description"] = "raw SAR fixture"
    return first, second, labels


@pytest.mark.parametrize("layout", ["first", "last"])
def test_export_preserves_raw_sensor_values_labels_and_source_row_ids(tmp_path, layout):
    source = tmp_path / "training.h5"
    first, second, labels = make_source(source, layout)
    output = tmp_path / "export/citydev_validation.h5"
    indices = np.array([1, 4, 8, 35])
    export_validation_h5(source, output, indices, split_id="fixture-split", batch_size=3, **SOURCE_METADATA)
    with h5py.File(output, "r") as result:
        np.testing.assert_array_equal(result["sen1"][()], first[indices])
        np.testing.assert_array_equal(result["sen2"][()], second[indices])
        np.testing.assert_array_equal(result["label"][()], labels[indices])
        np.testing.assert_array_equal(result["row_index_0_based"][()], indices)
        assert result["sen1"].dtype == first.dtype
        assert result["sen2"].dtype == second.dtype
        assert result["label"].dtype == labels.dtype
        assert result.attrs["complete"]
        assert not result.attrs["official_validation"]
        assert result.attrs["split_id"] == "fixture-split"
        assert result.attrs["source_file"] == "training.h5"
        assert result.attrs["copyright_notice"] == "upstream fixture notice"
        assert result.attrs["creator"] == "upstream fixture creator"
        assert result["sen1"].attrs["description"] == "raw SAR fixture"
        assert result.attrs["source_license_url"] == "upstream license notice"
        assert result.attrs["export_source_url"] == SOURCE_METADATA["source_url"]
        assert result.attrs["export_source_license_url"] == SOURCE_METADATA["source_license_url"]
    assert not output.with_name(output.name + ".partial").exists()


def test_export_never_overwrites_existing_output(tmp_path):
    source, output = tmp_path / "training.h5", tmp_path / "validation.h5"
    make_source(source, "first")
    output.write_bytes(b"existing output")
    with pytest.raises(FileExistsError):
        export_validation_h5(source, output, np.array([1, 4]), split_id="fixture", **SOURCE_METADATA)
    assert output.read_bytes() == b"existing output"


@pytest.mark.parametrize("indices", [[4, 1], [1, 1], [-1, 1], [1, 40], [0.5, 1], []])
def test_export_rejects_invalid_rows_without_creating_data(tmp_path, indices):
    source, output = tmp_path / "training.h5", tmp_path / "validation.h5"
    make_source(source, "first")
    with pytest.raises(ValueError):
        export_validation_h5(source, output, np.asarray(indices), split_id="fixture", **SOURCE_METADATA)
    assert not output.exists()
    assert not output.with_name(output.name + ".partial").exists()


def test_export_preserves_one_based_vector_labels(tmp_path):
    source, output = tmp_path / "training.h5", tmp_path / "validation.h5"
    make_source(source, "first")
    labels = (np.arange(40, dtype=np.int64) % 17) + 1
    with h5py.File(source, "a") as handle:
        del handle["label"]
        handle.create_dataset("label", data=labels)
    indices = np.array([0, 3, 16, 39])
    export_validation_h5(source, output, indices, split_id="fixture", **SOURCE_METADATA)
    with h5py.File(output, "r") as result:
        np.testing.assert_array_equal(result["label"][()], labels[indices])


@pytest.mark.parametrize("license_url", ["https://creativecommons.org/licenses/by/4.0/",
                                         "https://creativecommons.org/licenses/by-sa/4.0/"])
def test_export_records_explicit_license_without_replacing_upstream_notice(tmp_path, license_url):
    source, output = tmp_path / "training.h5", tmp_path / "validation.h5"
    make_source(source, "first")
    export_validation_h5(source, output, np.array([1, 4]), split_id="fixture",
                         source_url="https://example.org/actual-release", source_license_url=license_url)
    with h5py.File(output, "r") as result:
        assert result.attrs["export_source_license_url"] == license_url
        assert result.attrs["source_license_url"] == "upstream license notice"


def test_export_rejects_unspecified_license_before_creating_data(tmp_path):
    output = tmp_path / "validation.h5"
    with pytest.raises(ValueError, match="Explicit source and license"):
        export_validation_h5(tmp_path / "training.h5", output, np.array([1]), split_id="fixture",
                             source_url="https://example.org/actual-release", source_license_url=" ")
    assert not output.exists()
