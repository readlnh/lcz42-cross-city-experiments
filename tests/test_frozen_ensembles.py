import numpy as np
import pytest
from scipy.io import savemat

from lcz_ensemble.dataset import labels_to_class
from scripts.data.recreate_citydev_split import partition_by_cities
from scripts.eval.ensemble_scores import average_members, load_scores


def test_final_configurations_are_complete_and_independent():
    from lcz_ensemble.config import load_config, run_records

    dense = load_config("densenet")
    dino = load_config("dino_multichannel")
    assert [m["id"] for m in dense["members"]] == ["c01", "c02", "c04", "c05", "c07", "c09", "c11", "c13", "c14", "c15"]
    assert [m["epochs"] for m in dense["members"]] == [2, 10, 23, 2, 23, 3, 23, 29, 10, 20]
    assert [m["id"] for m in dino["members"]] == ["c00", "c01", "c04", "c07", "c09", "c10", "c11", "c12", "c13", "c15"]
    assert [m["epochs"] for m in dino["members"]] == [3, 1, 1, 2, 3, 3, 5, 3, 4, 4]
    masks = {}
    for config in (dense, dino):
        for member in config["members"]:
            if member["id"] in masks:
                assert member["channels"] == masks[member["id"]]
            masks[member["id"]] = member["channels"]
        rows = run_records(config)["training_rows.json"]["splits"]["train"]
        assert rows == list(range(352366))
    assert dense["normalization"] == dino["normalization"]
    assert len(masks) == 13


def test_member_average_preserves_class_and_row_order(tmp_path):
    values = []
    paths = []
    for member in range(10):
        score = np.full((3, 17), 0.01)
        score[:, member] += 0.83
        score /= score.sum(1, keepdims=True)
        values.append(score)
        path = tmp_path / f"c{member:02d}_scores.mat"
        savemat(path, {"scores": score, "row_index_0_based": np.arange(3),
                       "class_id_0_based": np.arange(17)})
        paths.append(path)
    np.testing.assert_allclose(average_members(paths, 3), np.mean(values, axis=0))
    savemat(paths[0], {"scores": values[0], "row_index_0_based": [2, 1, 0],
                       "class_id_0_based": np.arange(17)})
    with pytest.raises(ValueError, match="row/class order"):
        load_scores(paths[0], 3)


def test_citydev_partition_follows_frozen_city_groups():
    cities = np.array(["rome", "paris", "rome", "berlin", "paris"])
    rows = partition_by_cities(cities, {"train": ["rome", "berlin"], "dev": ["paris"]})
    np.testing.assert_array_equal(rows["train"], [0, 2, 3])
    np.testing.assert_array_equal(rows["dev"], [1, 4])
    with pytest.raises(ValueError, match="overlap or omit"):
        partition_by_cities(cities, {"train": ["rome"], "dev": ["paris"]})
    with pytest.raises(ValueError, match="overlap or omit"):
        partition_by_cities(cities, {"train": ["rome", "paris"], "dev": ["paris", "berlin"]})


def test_lcz_label_vector_formats():
    np.testing.assert_array_equal(labels_to_class(np.array([0, 1, 16])), [0, 1, 16])
    np.testing.assert_array_equal(labels_to_class(np.array([1, 2, 17])), [0, 1, 16])
    with pytest.raises(ValueError, match="LCZ label vector"):
        labels_to_class(np.array([0, 17]))
