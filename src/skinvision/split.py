"""Lesion-level split, stratified on the diagnosis.

The question this split answers is: how does a model do on new lesions from
the same mix/distribution of diagnoses? ``dx`` is the target label and class-distributions are held.

Age, sex, and body site are not stratification targets.A holdout by clinic or device would answer a different question.
"""

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from skinvision.config import (
    SPLIT_SEED,
    TARGET_COLUMN,
    TEST_FRACTION,
    TRAIN_FRACTION,
    VAL_FRACTION,
)


@dataclass(frozen=True)
class LesionSplit:
    """Lesion ids in each part of the experiment.

    Attributes:
        train_ids: Lesions the metadata model may fit on.
        val_ids: Lesions used only to choose the risk threshold.
        test_ids: Lesions used once, after the threshold is fixed.
    """

    train_ids: frozenset[str]
    val_ids: frozenset[str]
    test_ids: frozenset[str]


def split_lesions(lesions: pd.DataFrame, seed: int = SPLIT_SEED) -> LesionSplit:
    """Split lesions 60/20/20, stratified on ``dx``.

    The input must already be one row per lesion. Every photo of a lesion
    inherits the lesion's split later, via ``assign_split``.

    Args:
        lesions: Lesion table containing ``lesion_id`` and ``dx``.
        seed: Shuffle seed. The default lives in ``config``.

    Returns:
        Disjoint train, validation, and test id sets covering every lesion.

    Raises:
        ValueError: If a lesion appears twice or the fractions do not sum to 1.
    """
    if lesions["lesion_id"].duplicated().any():
        raise ValueError("split_lesions expects one row per lesion")
    fraction_sum = TRAIN_FRACTION + VAL_FRACTION + TEST_FRACTION
    if abs(fraction_sum - 1.0) > 1e-9:
        raise ValueError(f"Split fractions sum to {fraction_sum}, not 1")

    labels = lesions[TARGET_COLUMN].to_numpy()
    ids = lesions["lesion_id"].map(str).to_numpy()
    # outer is the test - rest split AND
    # inner is the 'rest' split into train and val
    outer = StratifiedShuffleSplit(
        n_splits=1,
        test_size=TEST_FRACTION,
        random_state=seed,
    )
    train_val_position, test_position = next(outer.split(ids, labels))
    inner = StratifiedShuffleSplit(
        n_splits=1,
        test_size=VAL_FRACTION / (TRAIN_FRACTION + VAL_FRACTION),
        random_state=seed,
    )
    train_position, val_position = next(
        inner.split(ids[train_val_position], labels[train_val_position])
    )
    # LesionSplit object records the positions that resulted from the split within test/train/val datasets.
    lesion_split = LesionSplit(
        train_ids=frozenset(ids[train_val_position][train_position]),
        val_ids=frozenset(ids[train_val_position][val_position]),
        test_ids=frozenset(ids[test_position]),
    )
    assert_no_leakage(lesion_split)
    return lesion_split


def assign_split(frame: pd.DataFrame, lesion_split: LesionSplit) -> pd.DataFrame:
    """Add a ``split`` column by looking up ``lesion_id``.

    Args:
        frame: Image rows or lesion rows.
        lesion_split: Output of ``split_lesions``.

    Returns:
        A copy of ``frame`` with ``split`` set to ``train``, ``val``, or ``test``.

    Raises:
        ValueError: If any lesion was not placed in the split.
    """
    mapping: dict[str, str] = {}
    mapping.update({lesion_id: "train" for lesion_id in lesion_split.train_ids})
    mapping.update({lesion_id: "val" for lesion_id in lesion_split.val_ids})
    mapping.update({lesion_id: "test" for lesion_id in lesion_split.test_ids})
    assigned = frame.copy()
    assigned["split"] = assigned["lesion_id"].map(str).map(mapping)
    if assigned["split"].isna().any():
        raise ValueError("Some lesions were not in the split")
    return assigned


def assert_no_leakage(lesion_split: LesionSplit) -> None:
    """Fail when one lesion could be learned from and then scored.

    Args:
        lesion_split: Train, validation, and test id sets.

    Raises:
        AssertionError: If any lesion id is in more than one set.
    """
    pairs = (
        ("train", "val", lesion_split.train_ids & lesion_split.val_ids),
        ("train", "test", lesion_split.train_ids & lesion_split.test_ids),
        ("val", "test", lesion_split.val_ids & lesion_split.test_ids),
    )
    leaked = [f"{len(overlap)} lesions are in both {left} and {right}" for left, right, overlap in pairs if overlap]
    if leaked:
        raise AssertionError("; ".join(leaked))
