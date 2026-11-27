"""Tests for the yes/no metrics and the validation cutoff."""

import numpy as np

from skinvision.metrics import choose_threshold, score


def test_always_benign_has_high_accuracy_and_zero_sensitivity() -> None:
    """Never escalating catches no cancers, but accuracy stays high when most cases are benign."""
    point = score(np.array([1, 0, 0, 0, 0]), np.zeros(5))
    assert point.sensitivity == 0.0
    assert point.specificity == 1.0
    assert point.accuracy == 0.8


def test_threshold_is_the_strictest_cutoff_that_holds_the_target() -> None:
    """The chosen cutoff is the highest one that still catches the required share of cancers."""
    truth = np.array([1, 1, 1, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.4, 0.7, 0.2, 0.1])
    threshold = choose_threshold(truth, scores, target_sensitivity=2 / 3)
    assert threshold == 0.8
    point = score(truth, scores >= threshold)
    assert point.sensitivity == 2 / 3
    assert point.specificity == 1.0


def test_impossible_target_escalates_everyone() -> None:
    """A target no cutoff can reach falls back to the lowest score, which escalates everyone."""
    assert choose_threshold(np.array([1, 0]), np.array([0.4, 0.9]), target_sensitivity=1.1) == 0.4
