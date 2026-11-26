"""Values that define the experiment.

Change the action set or the split fractions here. The rest of the package
reads these constants and names instead of repeating.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "docs" / "ML_Assessment_Dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

RAW_COLUMNS: tuple[str, ...] = (
    "lesion_id",
    "image_id",
    "dx",
    "dx_type",
    "age",
    "sex",
    "localization",
    "clinic_id",
    "device_version",
    "plan_type",
    "sv_recommendation",
)

# Conventional HAM10000 order. Reports and the confusion matrix use this order.
DX_CLASSES: tuple[str, ...] = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")

# Diagnoses for which the user should see a clinician.
ACTION_CLASSES: tuple[str, ...] = ("akiec", "bcc", "mel")

FEATURE_COLUMNS: tuple[str, ...] = ("age", "sex", "localization")
TARGET_COLUMN = "dx"

RECOMMENDATION_HIGH = "high"
RECOMMENDATION_LOW = "low"
RECOMMENDATION_UNASSESSABLE = "unassessable"

SPLIT_SEED = 42
TRAIN_FRACTION = 0.60
VAL_FRACTION = 0.20
TEST_FRACTION = 0.20

# Ages outside this inclusive range are treated as missing.
AGE_MIN_VALID = 1.0
AGE_MAX_VALID = 120.0
