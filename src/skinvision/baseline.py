"""Demographic baseline: can age, sex, and body site alone separate the diagnoses?

This is a lower bound, not the proposed system. The proposed system reads the
photo; see ``docs/model_design.md``.

``clinic_id``, ``device_version``, and ``plan_type`` are not features: they
describe where a row came from. ``sv_recommendation`` is not a feature or a
label: it is today's product, and learning from it would copy its mistakes.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from skinvision.config import ACTION_CLASSES, FEATURE_COLUMNS, SPLIT_SEED, TARGET_COLUMN
from skinvision.data import ADVICE_UNASSESSABLE, needs_clinician
from skinvision.metrics import (
    OperatingPoint,
    choose_threshold,
    per_class_recall,
    score,
    score_app_on_lesions,
)
from skinvision.split import assign_split, split_lesions


def build_pipeline() -> Pipeline:
    """Create the unfitted model.

    Missing age gets the training median, then age is scaled. Missing sex and
    site become their own ``missing`` level, then everything is one-hot
    encoded. Balanced class weights stop nevi from dominating the fit.

    Returns:
        A pipeline from ``FEATURE_COLUMNS`` to the seven diagnoses.
    """
    # Add simple pre-processing like median age imputing, and one-hot-encoding for categorical columns.
    preprocess = ColumnTransformer(
        [
            ("age", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["age"]),
            (
                "categories",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="missing"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                ["sex", "localization"],
            ),
        ]
    )
    classifier = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SPLIT_SEED)
    return Pipeline([("preprocess", preprocess), ("clf", classifier)])


def action_risk(model: Pipeline, lesions: pd.DataFrame) -> np.ndarray:
    """Sum the predicted probability of positive (cancerous) classes ``akiec``, ``bcc``, and ``mel``.

    Balanced class weights inflate the rare classes, so this score ranks
    lesions. It is not a calibrated chance of needing a clinician.

    Args:
        model: Fitted pipeline.
        lesions: Lesion rows with the feature columns.

    Returns:
        One risk score per row.
    """
    probabilities = model.predict_proba(_features(lesions))
    classes = list(model.classes_)
    return probabilities[:, [classes.index(name) for name in ACTION_CLASSES]].sum(axis=1)


@dataclass(frozen=True)
class Comparison:
    """Today's app and the demographic baseline on the same test lesions.

    Attributes:
        lesions: Lesion table with a ``split`` column.
        threshold: Risk cutoff chosen on validation.
        target_sensitivity: The app's sensitivity on validation lesions.
        app: The app on test lesions. Unassessable lesions are excluded.
        baseline: The baseline on the same decided test lesions.
        confusion: Seven-class confusion matrix on every test lesion.
        recall: Per-class recall of the baseline's top diagnosis.
    """

    lesions: pd.DataFrame
    threshold: float
    target_sensitivity: float
    app: OperatingPoint
    baseline: OperatingPoint
    confusion: np.ndarray
    recall: pd.Series


def compare_on_test(lesions: pd.DataFrame) -> Comparison:
    """Split, fit on train, choose a cutoff on validation, score test once.

    The cutoff is the strictest one that matches the app's validation
    sensitivity, so the question becomes: at equal sensitivity, how many
    false alarms does each rule raise?

    Args:
        lesions: Output of ``to_lesion_table``.

    Returns:
        Both operating points on test, plus the seven-class results.
    """
    lesions = assign_split(lesions, split_lesions(lesions))
    train = lesions[lesions["split"] == "train"]
    # _decided() skips the ASSESSABLE situations for now.
    val = _decided(lesions[lesions["split"] == "val"])
    test = lesions[lesions["split"] == "test"]
    test_decided = _decided(test)

    # Build model
    model = build_pipeline().fit(_features(train), train[TARGET_COLUMN])

    # Obtain a target based on the sv recommendation column
    target = score_app_on_lesions(val).sensitivity
    threshold = choose_threshold(_truth(val), action_risk(model, val), target)
    escalated = action_risk(model, test_decided) >= threshold
    confusion, recall = per_class_recall(test[TARGET_COLUMN], model.predict(_features(test)))

    app = score_app_on_lesions(test)
    return Comparison(
        lesions=lesions,
        threshold=threshold,
        target_sensitivity=target,
        app=app,
        baseline=score(_truth(test_decided), escalated, excluded=app.excluded),
        confusion=confusion,
        recall=recall,
    )


def _features(lesions: pd.DataFrame) -> pd.DataFrame:
    return lesions.loc[:, list(FEATURE_COLUMNS)]


def _truth(lesions: pd.DataFrame) -> np.ndarray:
    return lesions[TARGET_COLUMN].map(needs_clinician).to_numpy()


def _decided(lesions: pd.DataFrame) -> pd.DataFrame:
    return lesions[lesions["advice"] != ADVICE_UNASSESSABLE]
