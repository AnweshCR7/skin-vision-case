"""Load the assessment CSV, clean it, and build one row per lesion.

The CSV has 10,516 rows, 10,015 image ids, and 7,470 lesions. The 501
repeated image ids agree on the diagnosis, and sometimes disagree on clinic,
device, or the recorded recommendation (94 are both high and low).

Rules:

- Sex spellings collapse to ``male`` or ``female``. Anything else is missing.
- Site typos fold together (``trunck`` to ``trunk``, ``stomach`` to ``abdomen``).
- Ages outside 1 to 120 are missing.
- A repeated image keeps one row. If its copies disagree on the
  recommendation, ``high`` wins, then ``low``. Clinic and device are kept only
  when the copies agree.
- A lesion is escalated if any of its photos is high.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from skinvision.config import (
    ACTION_CLASSES,
    AGE_MAX_VALID,
    AGE_MIN_VALID,
    DATA_PATH,
    DX_CLASSES,
    RAW_COLUMNS,
    RECOMMENDATION_HIGH,
    RECOMMENDATION_LOW,
    RECOMMENDATION_UNASSESSABLE,
)

ADVICE_ESCALATED = "escalated"
ADVICE_REASSURED = "reassured"
ADVICE_UNASSESSABLE = "unassessable"

_SEX_MAP = {
    "male": "male",
    "man": "male",
    "m": "male",
    "female": "female",
    "woman": "female",
    "f": "female",
}

_SITE_MAP = {
    "lower_extremity": "lower extremity",
    "lower exrtemity": "lower extremity",
    "trunck": "trunk",
    "stomach": "abdomen",
    "arcal": "acral",
    "unknown": None,
    "": None,
}

_RECOMMENDATION_PRIORITY = {
    RECOMMENDATION_HIGH: 0,
    RECOMMENDATION_LOW: 1,
    RECOMMENDATION_UNASSESSABLE: 2,
}


def load_assessments_csv(path: Path | None = None) -> pd.DataFrame:
    """Read the assessment CSV.

    Args:
        path: CSV location. Defaults to the file shipped with the assignment.

    Returns:
        Content of the csv, with the original columns.
    """
    frame = pd.read_csv(path or DATA_PATH, dtype=str, keep_default_na=False)
    return frame.loc[:, list(RAW_COLUMNS)].copy()


def clean_sex(value: str) -> str | None:
    """Map a sex spelling to ``male``, ``female``, or missing.

    Args:
        value: Raw cell.

    Returns:
        ``male``, ``female``, or ``None``.
    """
    return _SEX_MAP.get(str(value).strip().lower())


def clean_site(value: str) -> str | None:
    """Fold site typos and synonyms into one spelling.

    Args:
        value: Raw localization cell.

    Returns:
        A cleaned site, or ``None`` when blank or unknown.
    """
    text = str(value).strip().lower()
    return _SITE_MAP.get(text, text)


def clean_age(value: str) -> float | None:
    """Parse age, treating blanks and impossible values as missing.

    Args:
        value: Raw age cell.

    Returns:
        Age in years, or ``None``.
    """
    age = pd.to_numeric(str(value).strip(), errors="coerce")
    if pd.isna(age) or not AGE_MIN_VALID <= age <= AGE_MAX_VALID:
        return None
    return float(age)


def needs_clinician(dx: str) -> bool:
    """Say whether a diagnosis should send the user to a clinician.

    Args:
        dx: One of the seven diagnosis codes.

    Returns:
        True for ``akiec``, ``bcc``, and ``mel``.

    Raises:
        ValueError: If ``dx`` is not a known code.
    """
    if dx not in DX_CLASSES:
        raise ValueError(f"Unknown diagnosis: {dx!r}")
    return dx in ACTION_CLASSES

# contains assumptions
def clean_assessments(raw: pd.DataFrame) -> pd.DataFrame:
    """This function cleans the data within the assessment CSV.

    Args:
        raw: DataFrame or Output of ``load_assessments``.

    Returns:
        One row per ``image_id``. ``sv_conflict`` is true when duplicate rows
        disagreed on the recommendation.
    """
    frame = raw.copy()
    for column in ("dx", "dx_type", "plan_type", "sv_recommendation"):
        frame[column] = frame[column].str.strip().str.lower()
    # Clean the columns with their specific filters.
    frame["age"] = frame["age"].map(clean_age)
    frame["sex"] = frame["sex"].map(clean_sex)
    frame["localization"] = frame["localization"].map(clean_site)

    # In case of image_id duplication, the logic is kept very simple for now:
    # 'first' simply keeps the value from the first encountered observation.
    # '_only_if_agreed' keeps the value if it's an agreement else considers it missing
    # to avoid giving a bias to one observation.
    # In case of duplicate (and different) sv_recommendation, we choose the most urgent value.

    images = frame.groupby("image_id", sort=False).agg(
        lesion_id=("lesion_id", "first"),
        dx=("dx", "first"),
        dx_type=("dx_type", "first"),
        age=("age", "first"),
        sex=("sex", "first"),
        localization=("localization", "first"),
        plan_type=("plan_type", "first"),
        clinic_id=("clinic_id", _only_if_agreed),
        device_version=("device_version", _only_if_agreed),
        sv_recommendation=("sv_recommendation", _most_urgent),
        sv_conflict=("sv_recommendation", lambda values: values.nunique() > 1),
    )
    return images.reset_index()

# contains assumptions
def to_lesion_table(images: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned photos into one row per lesion.

    Advice/Assumption: any high photo escalates the lesion. Only low and unassessable
    photos means no-action (benign). Only unassessable photos means no decision.

    Args:
        images: Output of ``clean_assessments``.

    Returns:
        One row per ``lesion_id``. ``contradictory`` is true when a lesion has
        both a high and a low photo. A lesion whose photos name two different
        sites gets a missing site.
    """
    recommendation = images["sv_recommendation"]
    counted = images.assign(
        is_high=recommendation == RECOMMENDATION_HIGH,
        is_low=recommendation == RECOMMENDATION_LOW,
    )
    # Assumption that dx always has the same value for the same lesion_id.
    lesions = counted.groupby("lesion_id", sort=True).agg(
        dx=("dx", "first"),
        dx_type=("dx_type", "first"),
        age=("age", "first"),
        sex=("sex", "first"),
        localization=("localization", _only_if_agreed),
        plan_type=("plan_type", "first"),
        n_images=("image_id", "size"),
        n_high=("is_high", "sum"),
        n_low=("is_low", "sum"),
    )
    lesions["advice"] = np.select(
        [lesions["n_high"] > 0, lesions["n_low"] > 0],
        [ADVICE_ESCALATED, ADVICE_REASSURED],
        default=ADVICE_UNASSESSABLE,
    )
    lesions["contradictory"] = (lesions["n_high"] > 0) & (lesions["n_low"] > 0)
    return lesions.reset_index()


def _only_if_agreed(values: pd.Series) -> object:
    """Keep a value only when every non-missing copy agrees."""
    unique = values.dropna().unique()
    return unique[0] if len(unique) == 1 else np.nan


def _most_urgent(values: pd.Series) -> str:
    """Pick high over low over unassessable."""
    return min(values, key=_RECOMMENDATION_PRIORITY.__getitem__)
