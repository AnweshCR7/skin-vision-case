"""Tests for the lesion split."""

import pandas as pd

from skinvision.config import DX_CLASSES
from skinvision.split import assert_no_leakage, assign_split, split_lesions


def test_split_is_disjoint_and_keeps_every_diagnosis() -> None:
    """Train, validation, and test share no lesions, and each part contains every diagnosis."""
    lesions = pd.DataFrame(
        [{"lesion_id": f"{dx}-{index}", "dx": dx} for dx in DX_CLASSES for index in range(20)]
    )
    lesion_split = split_lesions(lesions)
    assert_no_leakage(lesion_split)
    assert lesion_split.train_ids | lesion_split.val_ids | lesion_split.test_ids == set(lesions["lesion_id"])

    assigned = assign_split(lesions, lesion_split)
    for name in ("train", "val", "test"):
        assert set(assigned.loc[assigned["split"] == name, "dx"]) == set(DX_CLASSES)
