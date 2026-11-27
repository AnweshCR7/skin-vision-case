"""Yes/no metrics shared by today's app and by any model.

Sensitivity is the share of clinician-needed cases that were escalated.
Specificity is the share of benign cases that were not. Accuracy is kept only
to show why it misleads: most lesions are benign, so a rule that never
escalates still looks mostly right.

Unassessable rows have no yes/no decision. They are left out of the rates
and counted in ``excluded``.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from skinvision.config import DX_CLASSES, RECOMMENDATION_HIGH, RECOMMENDATION_LOW
from skinvision.data import ADVICE_ESCALATED, ADVICE_REASSURED, needs_clinician


@dataclass(frozen=True)
class OperatingPoint:
    """The four outcome counts of one yes/no decision.

    Attributes:
        true_positives: Escalated and needs a clinician.
        false_negatives: Not escalated and needs a clinician.
        true_negatives: Not escalated and benign.
        false_positives: Escalated and benign.
        excluded: Rows with no yes/no decision, such as unassessable photos.
    """

    true_positives: int
    false_negatives: int
    true_negatives: int
    false_positives: int
    excluded: int = 0

    @property
    def sensitivity(self) -> float:
        """Share of clinician-needed cases that were escalated."""
        return _rate(self.true_positives, self.true_positives + self.false_negatives)

    @property
    def specificity(self) -> float:
        """Share of benign cases that were not escalated."""
        return _rate(self.true_negatives, self.true_negatives + self.false_positives)

    @property
    def accuracy(self) -> float:
        """Share of decided cases the rule got right."""
        return _rate(self.true_positives + self.true_negatives, self.decided)

    @property
    def escalation_rate(self) -> float:
        """Share of decided cases that were escalated."""
        return _rate(self.true_positives + self.false_positives, self.decided)

    @property
    def decided(self) -> int:
        """Cases that received a yes/no decision."""
        return (
            self.true_positives
            + self.false_negatives
            + self.true_negatives
            + self.false_positives
        )

    def as_row(self, name: str) -> dict[str, object]:
        """Return the point as one table row for a notebook.

        Args:
            name: Label for the rule being scored.

        Returns:
            Rates and counts, keyed by readable column names.
        """
        return {
            "rule": name,
            "sensitivity": self.sensitivity,
            "specificity": self.specificity,
            "accuracy": self.accuracy,
            "escalation rate": self.escalation_rate,
            "caught": self.true_positives,
            "missed": self.false_negatives,
            "false alarms": self.false_positives,
            "unassessable": self.excluded,
        }


def score(y_true: np.ndarray, y_escalated: np.ndarray, excluded: int = 0) -> OperatingPoint:
    """Count outcomes for aligned yes/no arrays.

    Args:
        y_true: 1 when a clinician is needed.
        y_escalated: 1 when the rule escalates.
        excluded: Rows removed beforehand because they had no decision.

    Returns:
        The operating point.
    """
    truth = np.asarray(y_true, dtype=bool)
    escalated = np.asarray(y_escalated, dtype=bool)
    return OperatingPoint(
        true_positives=int(np.sum(escalated & truth)),
        false_negatives=int(np.sum(~escalated & truth)),
        true_negatives=int(np.sum(~escalated & ~truth)),
        false_positives=int(np.sum(escalated & ~truth)),
        excluded=excluded,
    )


def score_app_on_photos(images: pd.DataFrame) -> OperatingPoint:
    """Score today's high/low advice photo by photo.

    Args:
        images: Cleaned image table.

    Returns:
        Operating point. Unassessable photos are excluded.
    """
    return _score_advice(images, "sv_recommendation", RECOMMENDATION_HIGH, RECOMMENDATION_LOW)


def score_app_on_lesions(lesions: pd.DataFrame) -> OperatingPoint:
    """Score today's advice lesion by lesion (any high photo escalates).

    Args:
        lesions: Lesion table.

    Returns:
        Operating point. Lesions with only unassessable photos are excluded.
    """
    return _score_advice(lesions, "advice", ADVICE_ESCALATED, ADVICE_REASSURED)


def score_always_benign(lesions: pd.DataFrame) -> OperatingPoint:
    """Score a rule that never escalates, on the lesions the app decided.

    Args:
        lesions: Lesion table.

    Returns:
        Operating point with sensitivity zero.
    """
    decided = lesions["advice"].isin([ADVICE_ESCALATED, ADVICE_REASSURED])
    truth = lesions.loc[decided, "dx"].map(needs_clinician)
    return score(truth, np.zeros(len(truth)), excluded=int((~decided).sum()))


def choose_threshold(y_true: np.ndarray, scores: np.ndarray, target_sensitivity: float) -> float:
    """Pick the strictest cutoff that still reaches a sensitivity target.

    A higher cutoff escalates fewer people, so the highest passing cutoff is
    the most specific one. Call this on validation lesions only.

    Args:
        y_true: 1 when a clinician is needed.
        scores: Risk scores. Higher means more reason to escalate.
        target_sensitivity: Minimum share of positive cases to catch.

    Returns:
        The highest cutoff that meets the target. The lowest score, which
        escalates everyone, when no cutoff does.
    """
    truth = np.asarray(y_true, dtype=bool)
    risk = np.asarray(scores, dtype=float)
    passing = [
        cutoff
        for cutoff in np.unique(risk)
        if np.mean(risk[truth] >= cutoff) >= target_sensitivity - 1e-12
    ]
    return float(max(passing)) if passing else float(risk.min())


def per_class_recall(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, pd.Series]:
    """Confusion matrix and recall for each of the seven diagnoses.

    Args:
        y_true: True diagnosis codes.
        y_pred: Predicted diagnosis codes.

    Returns:
        The count matrix in ``DX_CLASSES`` order, and recall per class.
    """
    matrix = confusion_matrix(y_true, y_pred, labels=list(DX_CLASSES))
    support = matrix.sum(axis=1)
    recall = np.divide(
        np.diag(matrix),
        support,
        out=np.full(len(DX_CLASSES), np.nan),
        where=support > 0,
    )
    return matrix, pd.Series(recall, index=list(DX_CLASSES), name="recall")


def _score_advice(frame: pd.DataFrame, column: str, positive: str, negative: str) -> OperatingPoint:
    decided = frame[column].isin([positive, negative])
    truth = frame.loc[decided, "dx"].map(needs_clinician)
    escalated = frame.loc[decided, column] == positive
    return score(truth, escalated, excluded=int((~decided).sum()))


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else float("nan")
