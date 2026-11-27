"""Tests for cleaning and the diagnosis-to-action rule."""

import pandas as pd
import pytest

from skinvision.data import (
    clean_age,
    clean_assessments,
    clean_sex,
    clean_site,
    needs_clinician,
    to_lesion_table,
)


def test_sex_spellings_collapse() -> None:
    """Known spellings become male or female, and unknown values become missing."""
    assert clean_sex("Male") == "male"
    assert clean_sex("woman") == "female"
    assert clean_sex("M") == "male"
    assert clean_sex("Unknown") is None
    assert clean_sex("") is None


def test_site_typos_fold_together() -> None:
    """Typos and synonyms map to one site name, and unknown stays missing."""
    assert clean_site("lower exrtemity") == "lower extremity"
    assert clean_site("lower_extremity") == "lower extremity"
    assert clean_site("Trunck") == "trunk"
    assert clean_site("stomach") == "abdomen"
    assert clean_site("unknown") is None
    assert clean_site("face") == "face"


def test_impossible_ages_are_missing() -> None:
    """Blank, zero, and ages above 120 are missing. A normal age is kept."""
    assert clean_age("") is None
    assert clean_age("0") is None
    assert clean_age("156") is None
    assert clean_age("45") == 45.0


def test_action_classes() -> None:
    """Only akiec, bcc, and mel need a clinician. An unknown code is rejected."""
    assert [dx for dx in ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc") if needs_clinician(dx)] == [
        "akiec",
        "bcc",
        "mel",
    ]
    with pytest.raises(ValueError):
        needs_clinician("psoriasis")


def test_duplicate_observation_keeps_high_and_drops_disagreed_clinic() -> None:
    """Two rows for one photo become one. High wins, and a disagreed clinic is dropped."""
    observations = clean_assessments(
        pd.DataFrame(
            [
                _row(sv_recommendation="low", clinic_id="clinic_1", age=""),
                _row(sv_recommendation="high", clinic_id="clinic_2", age="80"),
            ]
        )
    )
    assert len(observations) == 1
    assert observations.loc[0, "sv_recommendation"] == "high"
    assert bool(observations.loc[0, "sv_conflict"])
    assert pd.isna(observations.loc[0, "clinic_id"])
    assert observations.loc[0, "age"] == 80.0


def test_any_high_observation_escalates_the_lesion() -> None:
    """Any high photo escalates the lesion. Disagreeing sites become missing."""
    images = clean_assessments(
        pd.DataFrame(
            [
                _row(lesion_id="1", image_id="a", sv_recommendation="low"),
                _row(lesion_id="1", image_id="b", sv_recommendation="unassessable"),
                _row(lesion_id="2", image_id="c", sv_recommendation="low", localization="trunk"),
                _row(lesion_id="2", image_id="d", sv_recommendation="high", localization="back"),
                _row(lesion_id="3", image_id="e", sv_recommendation="unassessable"),
            ]
        )
    )
    lesions = to_lesion_table(images).set_index("lesion_id")
    assert lesions["advice"].to_dict() == {"1": "reassured", "2": "escalated", "3": "unassessable"}
    assert bool(lesions.loc["2", "contradictory"])
    assert pd.isna(lesions.loc["2", "localization"])


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "lesion_id": "1",
        "image_id": "10",
        "dx": "mel",
        "dx_type": "histo",
        "age": "40",
        "sex": "male",
        "localization": "back",
        "clinic_id": "clinic_1",
        "device_version": "v2.0",
        "plan_type": "single check",
        "sv_recommendation": "high",
    }
    row.update(overrides)
    return row
