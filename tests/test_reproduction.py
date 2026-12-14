import pytest

from roadopt.dataset import load_split, verify_data, write_splits


def test_verify_data_detects_a_changed_image_even_with_the_same_filename(tmp_path):
    config = {
        "_root": tmp_path, "data_dir": "data", "splits_dir": "splits",
        "dataset": "fixture", "labels_sha256": "test-archive",
        "split_seed": 2026, "split_sizes": {"dev": 1, "optimization": 1, "test": 1},
    }
    ids = write_splits(config, {"000001": 0, "000002": 0, "000003": 0}, config["labels_sha256"])
    root = tmp_path / "data" / "training"
    (root / "image_2").mkdir(parents=True)
    (root / "label_2").mkdir()
    image_id, = ids["dev"]
    image = root / "image_2" / f"{image_id}.png"
    (root / "label_2" / f"{image_id}.txt").write_text("")
    image.write_bytes(b"original")
    _, digest = load_split(config, "dev")
    config["pilot_data_sha256"] = {"dev": digest}
    assert verify_data(config, ["dev"])["dev"]["matches_pilot"] is True

    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs from the reference pilot"):
        verify_data(config, ["dev"])
