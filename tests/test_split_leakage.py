import json
import os
import pytest

import check_split_leakage


def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"dummy")


def test_check_split_leakage_passes_for_disjoint_video_ids(tmp_path):
    _touch(tmp_path / "Train" / "FAKE" / "vidA_001.jpg")
    _touch(tmp_path / "Train" / "REAL" / "vidB_002.jpg")
    _touch(tmp_path / "Validation" / "FAKE" / "vidC_001.jpg")
    _touch(tmp_path / "Test" / "REAL" / "vidD_001.jpg")

    ids = check_split_leakage.check_split_leakage(str(tmp_path))
    assert ids["Train"] == {"vidA", "vidB"}
    assert ids["Validation"] == {"vidC"}
    assert ids["Test"] == {"vidD"}


def test_check_split_leakage_raises_on_overlap(tmp_path):
    _touch(tmp_path / "Train" / "FAKE" / "vidShared_001.jpg")
    _touch(tmp_path / "Validation" / "FAKE" / "vidC_001.jpg")
    _touch(tmp_path / "Test" / "FAKE" / "vidShared_002.jpg")

    with pytest.raises(AssertionError, match="Train & Test"):
        check_split_leakage.check_split_leakage(str(tmp_path))


def test_check_split_leakage_raises_when_filenames_lack_delimiter(tmp_path):
    _touch(tmp_path / "Train" / "FAKE" / "image001.jpg")
    _touch(tmp_path / "Train" / "REAL" / "image002.jpg")
    _touch(tmp_path / "Validation" / "FAKE" / "vidC_001.jpg")
    _touch(tmp_path / "Test" / "REAL" / "vidD_001.jpg")

    with pytest.raises(ValueError, match="lack the delimiter"):
        check_split_leakage.check_split_leakage(str(tmp_path))


def test_check_split_leakage_groups_fake_with_original_source_video(tmp_path):
    metadata = {
        "fakeX.mp4": {"label": "FAKE", "original": "realSource.mp4"},
        "realSource.mp4": {"label": "REAL", "original": None},
    }
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")

    _touch(tmp_path / "Train" / "FAKE" / "fakeX_001.jpg")
    _touch(tmp_path / "Validation" / "FAKE" / "vidVal_001.jpg")
    _touch(tmp_path / "Test" / "REAL" / "realSource_003.jpg")

    with pytest.raises(AssertionError, match="Train & Test"):
        check_split_leakage.check_split_leakage(str(tmp_path), metadata_paths=[str(meta_path)])
