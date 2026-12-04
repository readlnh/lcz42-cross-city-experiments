"""CPU engineering fixtures for evaluation; no real LCZ42 labels or predictions."""

import json
from argparse import Namespace

import h5py
import numpy as np
import pytest
from scipy.io import savemat

from lcz_ensemble import cli
from scripts.eval import evaluate as evaluation


def files(tmp_path, labels=None, predictions=None):
    labels = np.arange(17) if labels is None else labels
    predictions = np.arange(len(labels)) % 17 if predictions is None else predictions
    n = len(labels)
    scores = np.full((n, 17), 0.001)
    scores[np.arange(n), predictions] += 1
    scores /= scores.sum(axis=1, keepdims=True)
    score_path, label_path = tmp_path / "mean.mat", tmp_path / "labels.npz"
    savemat(score_path, {"scores": scores, "row_index_0_based": np.arange(n), "class_id_0_based": np.arange(17)})
    np.savez(label_path, labels=labels, row_index_0_based=np.arange(n), class_id_0_based=np.arange(17))
    return score_path, label_path


def replace_npz(path, **changes):
    with np.load(path) as data:
        contents = {key: data[key] for key in data.files}
    np.savez(path, **{**contents, **changes})


@pytest.mark.parametrize("family", ["densenet", "dino_multichannel"])
def test_known_confusion_and_fixed_class_f1(tmp_path, family):
    predictions = np.arange(17)
    predictions[0] = 1
    scores, labels = files(tmp_path, predictions=predictions)
    result = evaluation.evaluate(family, scores, labels, expected_rows=17)
    assert result["metrics"]["accuracy"] == pytest.approx(16 / 17)
    assert result["metrics"]["macro_f1"] == pytest.approx((15 + 2 / 3) / 17)
    assert result["historical"]["source"].endswith(evaluation.HISTORICAL_FILES[family])
    assert result["difference_percentage_points"] is None  # Tiny fixture is not the official test cohort.


def test_absent_classes_still_contribute_to_17_class_macro_f1(tmp_path):
    scores, labels = files(tmp_path, labels=np.array([0, 0, 0]), predictions=np.array([0, 0, 0]))
    result = evaluation.evaluate("densenet", scores, labels, expected_rows=3)
    assert result["metrics"]["accuracy"] == 1
    assert result["metrics"]["macro_f1"] == pytest.approx(1 / 17)


def test_one_hot_and_vector_labels_give_identical_results(tmp_path):
    scores, labels = files(tmp_path)
    vector = evaluation.evaluate("densenet", scores, labels, expected_rows=17)
    replace_npz(labels, labels=np.eye(17, dtype=np.uint8))
    assert evaluation.evaluate("densenet", scores, labels, expected_rows=17) == vector


@pytest.mark.parametrize("field,value", [
    ("row_index_0_based", np.arange(17)[::-1]),
    ("row_index_0_based", np.zeros(17, dtype=int)),
    ("row_index_0_based", np.arange(17) + 1),
    ("row_index_0_based", np.arange(17, dtype=float)),
    ("class_id_0_based", np.arange(17)[::-1]),
    ("class_id_0_based", np.arange(1, 18)),
    ("labels", np.arange(1, 18)),
    ("labels", np.arange(17) + 0.5),
    ("labels", np.full(17, np.nan)),
    ("labels", np.eye(17) * 0.9),
    ("labels", np.ones((17, 17))),
    ("labels", np.arange(17).reshape(1, 17)),
])
def test_invalid_label_numbering_shape_or_alignment_rejected(tmp_path, field, value):
    scores, labels = files(tmp_path)
    replace_npz(labels, **{field: value})
    with pytest.raises(ValueError):
        evaluation.evaluate("densenet", scores, labels, expected_rows=17)


def test_missing_label_row_metadata_is_rejected(tmp_path):
    scores, labels = files(tmp_path)
    np.savez(labels, labels=np.arange(17), class_id_0_based=np.arange(17))
    with pytest.raises(ValueError, match="requires"):
        evaluation.evaluate("densenet", scores, labels, expected_rows=17)


@pytest.mark.parametrize("field", ["row_index_0_based", "class_id_0_based"])
def test_prediction_order_metadata_is_checked(tmp_path, field):
    from scipy.io import loadmat

    scores, labels = files(tmp_path)
    data = {k: v for k, v in loadmat(scores).items() if not k.startswith("__")}
    data[field] = np.arange(17)[::-1]
    savemat(scores, data)
    with pytest.raises(ValueError, match="row/class order"):
        evaluation.evaluate("densenet", scores, labels, expected_rows=17)


def test_invalid_probabilities_and_wrong_row_count_are_rejected(tmp_path):
    scores, labels = files(tmp_path)
    with pytest.raises(ValueError):
        evaluation.evaluate("densenet", scores, labels, expected_rows=16)
    savemat(scores, {"scores": np.ones((17, 17)), "row_index_0_based": np.arange(17),
                    "class_id_0_based": np.arange(17)})
    with pytest.raises(ValueError, match="probabilities"):
        evaluation.evaluate("densenet", scores, labels, expected_rows=17)


def test_txt_predictions_without_alignment_metadata_are_rejected(tmp_path):
    scores, labels = files(tmp_path)
    with pytest.raises(ValueError, match="TXT cannot verify"):
        evaluation.evaluate("densenet", scores.with_suffix(".txt"), labels, expected_rows=17)


@pytest.mark.parametrize("family", ["densenet", "dino_multichannel"])
@pytest.mark.parametrize("label_format", ["npz", "h5"])
def test_public_cpu_entry_compares_to_historical_record(tmp_path, monkeypatch, capsys, family, label_format):
    n = evaluation.EXPECTED_ROWS
    scores, labels = files(tmp_path, labels=np.arange(n) % 17)
    if label_format == "h5":
        labels = tmp_path / "testing.h5"
        with h5py.File(labels, "w") as source:
            source.create_dataset("label", data=np.eye(17, dtype=np.uint8)[np.arange(n) % 17])
    output = tmp_path / "report.json"
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("evaluation launched a GPU stage"))
    cli.main(["evaluate", "--family", family, "--scores", str(scores),
              "--labels", str(labels), "--output", str(output)])
    result = json.loads(output.read_text())
    assert result["rows"] == n
    assert result["metrics"] == {"accuracy": 1.0, "macro_f1": 1.0}
    record = json.loads((evaluation.ROOT / "results/recorded" / evaluation.HISTORICAL_FILES[family]).read_text())
    for key in ("accuracy", "macro_f1"):
        assert result["historical"]["metrics"][key] == record["metrics"][key]
        assert result["difference_percentage_points"][key] == pytest.approx(100 * (1 - record["metrics"][key]))
    assert json.loads(capsys.readouterr().out) == result
    # Report contains metrics only, not per-sample labels or predictions.
    assert '"labels"' not in output.read_text() and '"scores"' not in output.read_text()
    with pytest.raises(FileExistsError):
        evaluation.run(Namespace(family=family, scores=scores, labels=labels, output=output))
    assert json.loads(output.read_text()) == result


def test_invalid_input_never_creates_a_report(tmp_path):
    scores, labels = files(tmp_path)  # Only 17 fixture rows, not a 24,188-row test set.
    output = tmp_path / "unused/report.json"
    with pytest.raises(ValueError):
        evaluation.run(Namespace(family="densenet", scores=scores, labels=labels, output=output))
    assert not output.parent.exists()


@pytest.mark.parametrize("family", ["densenet", "dino_multichannel"])
@pytest.mark.parametrize("layout", ["vector", "one_hot", "class_first"])
def test_official_h5_and_npz_compute_identical_metrics(tmp_path, family, layout):
    n = 23
    truth = np.arange(n) % 17
    predictions = truth.copy()
    predictions[0] = 1
    scores, npz = files(tmp_path, labels=truth, predictions=predictions)
    h5 = tmp_path / "testing.h5"
    labels = truth if layout == "vector" else np.eye(17, dtype=np.uint8)[truth]
    if layout == "class_first":
        labels = labels.T
    with h5py.File(h5, "w") as source:
        source.create_dataset("label", data=labels)
    before = h5.read_bytes()
    original = evaluation.evaluate(family, scores, npz, expected_rows=n)
    direct = evaluation.evaluate(family, scores, h5, expected_rows=n)
    assert direct["metrics"] == original["metrics"]
    assert direct["historical"] == original["historical"]
    assert direct["alignment"]["label_format"] == "H5"
    assert "official file row/class order assumed" in direct["alignment"]["checked"]
    assert h5.read_bytes() == before


@pytest.mark.parametrize("suffix", [".h5", ".hdf5"])
def test_h5_only_reads_label_and_optional_alignment_metadata(tmp_path, monkeypatch, suffix):
    scores, _ = files(tmp_path)
    labels = tmp_path / ("testing" + suffix)
    with h5py.File(labels, "w") as source:
        source.create_dataset("label", data=np.eye(17, dtype=np.uint8))
        source.create_dataset("row_index_0_based", data=np.arange(17))
        source.create_dataset("class_id_0_based", data=np.arange(17))
        source.create_dataset("sen2", shape=(17, 32, 32, 10), chunks=(1, 32, 32, 10), dtype="float32")
    getitem = h5py.Dataset.__getitem__

    def no_sensor_reads(dataset, key):
        assert dataset.name in ("/label", "/row_index_0_based", "/class_id_0_based")
        return getitem(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", no_sensor_reads)
    result = evaluation.evaluate("densenet", scores, labels, expected_rows=17)
    assert result["metrics"] == {"accuracy": 1.0, "macro_f1": 1.0}


@pytest.mark.parametrize("metadata,value", [
    ("row_index_0_based", np.arange(23)[::-1]),
    ("row_index_0_based", np.zeros(23, dtype=int)),
    ("row_index_0_based", np.arange(23) + 1),
    ("class_id_0_based", np.arange(17)[::-1]),
    ("class_id_0_based", np.arange(17) + 1),
])
def test_h5_rejects_noncanonical_explicit_alignment_metadata(tmp_path, metadata, value):
    scores, _ = files(tmp_path, labels=np.arange(23) % 17)
    labels = tmp_path / "testing.h5"
    with h5py.File(labels, "w") as source:
        source.create_dataset("label", data=np.eye(17, dtype=np.uint8)[np.arange(23) % 17])
        source.create_dataset(metadata, data=value)
    with pytest.raises(ValueError, match="canonical order"):
        evaluation.evaluate("densenet", scores, labels, expected_rows=23)


@pytest.mark.parametrize("labels", [
    np.arange(24) % 17, np.zeros((23, 1)), (np.arange(23) % 17) + 1,
    np.full(23, np.nan), np.full(23, -1), np.arange(23) + 0.5,
    np.ones((23, 17)), np.zeros((17, 23)), np.eye(17)[np.arange(23) % 17] * 0.9,
])
def test_h5_rejects_invalid_count_shapes_class_ids_and_encoding(tmp_path, labels):
    scores, _ = files(tmp_path, labels=np.arange(23) % 17)
    path = tmp_path / "testing.h5"
    with h5py.File(path, "w") as source:
        source.create_dataset("label", data=labels)
    with pytest.raises(ValueError):
        evaluation.evaluate("densenet", scores, path, expected_rows=23)


@pytest.mark.parametrize("group_instead", [False, True])
def test_h5_without_label_dataset_reports_how_to_provide_labels(tmp_path, group_instead):
    path = tmp_path / "testing.h5"
    with h5py.File(path, "w") as source:
        if group_instead:
            source.create_group("label")
    with pytest.raises(ValueError, match="H5 has no label dataset"):
        evaluation.load_labels(path, 24188)
