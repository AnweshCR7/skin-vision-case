"""Tests for joining an assessment image id to a local HAM10000 file."""

from pathlib import Path

import pandas as pd
import pytest

from skinvision.image_baseline import isic_filename, resolve_image_paths


def test_numeric_id_becomes_the_isic_file_name() -> None:
    """The CSV id 27419 is the file ISIC_0027419.jpg."""
    assert isic_filename("27419") == "ISIC_0027419.jpg"
    assert isic_filename("24306") == "ISIC_0024306.jpg"


def test_resolve_finds_a_file_in_either_folder(tmp_path: Path) -> None:
    """An id is found whether its JPEG sits in part 1 or part 2."""
    part_1 = tmp_path / "part_1"
    part_2 = tmp_path / "part_2"
    part_1.mkdir()
    part_2.mkdir()
    (part_1 / "ISIC_0024306.jpg").write_bytes(b"a")
    (part_2 / "ISIC_0031633.jpg").write_bytes(b"b")

    paths = resolve_image_paths(pd.Series(["24306", "31633", "24306"]), [part_1, part_2])

    assert Path(paths.iloc[0]).name == "ISIC_0024306.jpg"
    assert Path(paths.iloc[1]).parent.name == "part_2"
    assert paths.iloc[0] == paths.iloc[2]


def test_missing_image_is_rejected(tmp_path: Path) -> None:
    """An id with no JPEG fails before any features are extracted."""
    folder = tmp_path / "part_1"
    folder.mkdir()
    (folder / "ISIC_0024306.jpg").write_bytes(b"a")
    with pytest.raises(FileNotFoundError, match="31633"):
        resolve_image_paths(pd.Series(["24306", "31633"]), [folder])


def test_duplicate_file_for_one_id_is_rejected(tmp_path: Path) -> None:
    """The same image id in both folders is an ambiguous path."""
    part_1 = tmp_path / "part_1"
    part_2 = tmp_path / "part_2"
    part_1.mkdir()
    part_2.mkdir()
    (part_1 / "ISIC_0024306.jpg").write_bytes(b"a")
    (part_2 / "ISIC_0024306.jpg").write_bytes(b"b")
    with pytest.raises(ValueError, match="Duplicate"):
        resolve_image_paths(pd.Series(["24306"]), [part_1, part_2])
