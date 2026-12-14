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
