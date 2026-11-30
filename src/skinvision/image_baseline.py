"""Image baseline from frozen ResNet-18 features.

The assessment file stores a numeric image id. The photo on disk is
``ISIC_<id>.jpg`` under the two HAM10000 folders. This script writes a copy
of the assessment table with a local ``image_path`` column, extracts one
512-d vector per photo, averages the photos of each lesion, and fits a
logistic regression on those vectors.

By default the network keeps its ImageNet weights. Pass ``--checkpoint-path``
to embed photos with a fine-tuned ResNet-18 instead. Only the logistic
regression is fit on the training lesions. The cutoff is chosen on validation
lesions so the sensitivity matches today's app, then applied once to the test
lesions.

Run:

    uv run python -m skinvision.image_baseline
    uv run python -m skinvision.image_baseline --checkpoint-path outputs/resnet18_finetuned.pt
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from skinvision.baseline import compare_on_test
from skinvision.config import (
    ACTION_CLASSES,
    DATA_PATH,
    OUTPUT_DIR,
    SPLIT_SEED,
    TARGET_COLUMN,
)
from skinvision.data import (
    ADVICE_UNASSESSABLE,
    clean_assessments,
    load_assessments_csv,
    needs_clinician,
    to_lesion_table,
)
from skinvision.metrics import OperatingPoint, choose_threshold, score, score_app_on_lesions
from skinvision.split import assign_split, split_lesions

DEFAULT_IMAGE_DIRS = (
    Path.home() / "Downloads" / "HAM10000_images_part_1",
    Path.home() / "Downloads" / "HAM10000_images_part_2",
)
PATH_CSV = OUTPUT_DIR / "assessment_with_image_path.csv"
FEATURE_CACHE = OUTPUT_DIR / "resnet18_features.npz"
FEATURE_DIM = 512
_ISIC_NAME = re.compile(r"ISIC_(\d+)", re.IGNORECASE)


def isic_filename(image_id: str) -> str:
    """Return the HAM10000 file name for a numeric image id.

    The assessment CSV stores ``27419``. The file on disk is ``ISIC_0027419.jpg``.

    Args:
        image_id: Numeric id from the assessment table.

    Returns:
        The file name, including the ``.jpg`` suffix.
    """
    return f"ISIC_{int(str(image_id).strip()):07d}.jpg"


def resolve_image_paths(image_ids: pd.Series, roots: list[Path]) -> pd.Series:
    """Map each image id to one existing file under ``roots``.

    Args:
        image_ids: Image ids, one per assessment row. Duplicates are allowed.
        roots: Directories that hold the HAM10000 JPEGs.

    Returns:
        Absolute path strings, aligned with ``image_ids``.

    Raises:
        FileNotFoundError: If a directory is missing or an id has no file.
        ValueError: If two files claim the same image id.
    """
    lookup: dict[str, Path] = {}
    for root in roots:
        directory = root.expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {directory}")
        for path in directory.iterdir():
            match = _ISIC_NAME.fullmatch(path.stem)
            if path.suffix.lower() != ".jpg" or match is None:
                continue
            image_id = str(int(match.group(1)))
            if image_id in lookup:
                raise ValueError(f"Duplicate image file for {image_id}: {lookup[image_id]} and {path}")
            lookup[image_id] = path.resolve()

    missing = [image_id for image_id in pd.unique(image_ids) if str(image_id) not in lookup]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images have no file. First missing ids: {missing[:5]}"
        )
    return image_ids.map(lambda image_id: str(lookup[str(image_id)]))


def write_path_table(csv_path: Path, roots: list[Path]) -> pd.DataFrame:
    """Write a copy of the assessment CSV with a local ``image_path`` column.

    The source file is left unchanged. Paths are absolute and specific to
    this machine, so the copy lives under ``outputs/``.

    Args:
        csv_path: Assessment CSV.
        roots: Directories passed to ``resolve_image_paths``.

    Returns:
        The assessment rows plus ``image_path``.
    """
    raw = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    with_paths = raw.assign(image_path=resolve_image_paths(raw["image_id"], roots))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with_paths.to_csv(PATH_CSV, index=False)
    unique_paths = with_paths.drop_duplicates("image_id")
    print(
        f"Wrote {PATH_CSV.name} for {len(with_paths):,} rows "
        f"({unique_paths['image_id'].nunique():,} images)."
    )
    for root in roots:
        directory = root.expanduser().resolve()
        count = int(unique_paths["image_path"].map(lambda path: Path(path).parent == directory).sum())
        print(f"  {directory.name}: {count:,} images")
    return unique_paths.loc[:, ["image_id", "image_path"]].reset_index(drop=True)


def load_or_extract(
    images: pd.DataFrame,
    batch_size: int,
    reextract: bool,
    checkpoint_path: Path | None = None,
) -> pd.DataFrame:
    """Return one 512-d ResNet-18 vector per image, using the cache when it matches.

    Args:
        images: Unique images with ``image_id`` and ``image_path``.
        batch_size: Photos per forward pass.
        reextract: Extract again even when the cache covers these ids.
        checkpoint_path: Fine-tuned weights. ImageNet weights when omitted.

    Returns:
        ``image_id`` plus ``f000`` ... ``f511``.
    """
    image_ids = images["image_id"].astype(str).tolist()
    cache_path = _feature_cache(checkpoint_path)
    stamp = _checkpoint_stamp(checkpoint_path)
    cached = _read_cache(image_ids, cache_path, stamp)
    if cached is not None and not reextract:
        print(f"Loaded cached features from {cache_path.name}.")
        features = cached
    else:
        source = checkpoint_path.name if checkpoint_path else "ImageNet weights"
        print(f"Extracting ResNet-18 features for {len(image_ids):,} images from {source}.")
        features = extract_features(images["image_path"].tolist(), batch_size, checkpoint_path)
        if features.shape != (len(image_ids), FEATURE_DIM):
            raise RuntimeError(f"Expected features {(len(image_ids), FEATURE_DIM)}, got {features.shape}.")
        payload = {"image_id": np.asarray(image_ids), "features": features}
        if stamp is not None:
            payload["stamp"] = np.asarray(stamp)
        np.savez_compressed(cache_path, **payload)
        print(f"Wrote {cache_path.name}.")
    columns = [f"f{index:03d}" for index in range(FEATURE_DIM)]
    return pd.DataFrame(features, columns=columns).assign(image_id=image_ids)


def extract_features(
    paths: list[str],
    batch_size: int,
    checkpoint_path: Path | None = None,
) -> np.ndarray:
    """Embed each photo with a frozen ResNet-18.

    Args:
        paths: JPEG paths, in the order the rows should come back.
        batch_size: Photos per forward pass.
        checkpoint_path: Fine-tuned weights. ImageNet weights when omitted.

    Returns:
        Array of shape ``(len(paths), 512)``.
    """
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    model, transform = _feature_extractor(checkpoint_path)
    device = _torch_device(torch)
    model.to(device)
    model.eval()
    print(f"  device {device}, batch size {batch_size}.")

    class _Photos(Dataset):
        def __len__(self) -> int:
            return len(paths)

        def __getitem__(self, index: int) -> torch.Tensor:
            with Image.open(paths[index]) as image:
                return transform(image.convert("RGB"))

    loader = DataLoader(_Photos(), batch_size=batch_size, shuffle=False, num_workers=0)
    chunks: list[np.ndarray] = []
    seen = 0
    with torch.inference_mode():
        for batch_number, batch in enumerate(loader, start=1):
            chunks.append(model(batch.to(device)).cpu().numpy())
            seen += len(batch)
            if batch_number == 1 or batch_number % 25 == 0 or batch_number == len(loader):
                print(f"  {seen:,} / {len(paths):,}", flush=True)
    return np.concatenate(chunks, axis=0).astype(np.float32)


def pooled_lesion_features(feature_rows: pd.DataFrame, csv_path: Path) -> pd.DataFrame:
    """Average the photo vectors of each lesion and attach the cleaned lesion table.

    Args:
        feature_rows: One ResNet vector per ``image_id``.
        csv_path: Assessment CSV the features were built from.

    Returns:
        One row per lesion, including the feature columns and the split.
    """
    images = clean_assessments(load_assessments_csv(csv_path))
    photos = images.merge(feature_rows, on="image_id", how="left", validate="one_to_one")
    columns = [column for column in feature_rows.columns if column != "image_id"]
    if photos[columns].isna().any().any():
        raise ValueError("Some photos have no ResNet features.")
    pooled = photos.groupby("lesion_id", sort=False)[columns].mean()
    lesions = to_lesion_table(images).merge(pooled, on="lesion_id", how="left", validate="one_to_one")
    if lesions[columns].isna().any().any():
        raise ValueError("Some lesions have no ResNet features.")
    return assign_split(lesions, split_lesions(lesions))


def score_image_baseline(lesions: pd.DataFrame) -> tuple[float, float, OperatingPoint]:
    """Fit on train, choose the cutoff on validation, and score the test lesions.

    Args:
        lesions: Lesion table with a ``split`` column and ``f000`` ... ``f511``.

    Returns:
        The validation sensitivity target, the cutoff, and the test operating point.
    """
    columns = [column for column in lesions.columns if column.startswith("f")]
    train = lesions[lesions["split"] == "train"]
    val = lesions[(lesions["split"] == "val") & (lesions["advice"] != ADVICE_UNASSESSABLE)]
    test = lesions[lesions["split"] == "test"]
    test_decided = test[test["advice"] != ADVICE_UNASSESSABLE]

    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SPLIT_SEED),
            ),
        ]
    )
    model.fit(train.loc[:, columns], train[TARGET_COLUMN])
    missing = [name for name in ACTION_CLASSES if name not in model.classes_]
    if missing:
        raise RuntimeError(f"The image model did not see these diagnoses: {missing}")

    target = score_app_on_lesions(val).sensitivity
    threshold = choose_threshold(_truth(val), _action_risk(model, val.loc[:, columns]), target)
    escalated = _action_risk(model, test_decided.loc[:, columns]) >= threshold
    app = score_app_on_lesions(test)
    point = score(_truth(test_decided), escalated, excluded=app.excluded)
    return target, threshold, point


def main() -> None:
    """Resolve paths, extract features, and print the image baseline."""
    args = _parse_args()
    images = write_path_table(args.csv, args.images)
    lesions = pooled_lesion_features(
        load_or_extract(images, args.batch_size, args.reextract, args.checkpoint_path),
        args.csv,
    )
    demographic = compare_on_test(to_lesion_table(clean_assessments(load_assessments_csv(args.csv))))
    target, threshold, image_point = score_image_baseline(lesions)
    image_name = (
        "image baseline (fine-tuned ResNet-18)"
        if args.checkpoint_path
        else "image baseline (ResNet-18)"
    )
    table = pd.DataFrame(
        [
            demographic.app.as_row("current sv application"),
            demographic.baseline.as_row("demographic baseline"),
            image_point.as_row(image_name),
        ]
    ).set_index("rule")
    print(
        f"\nDemographic cutoff {demographic.threshold:.3f}. Image cutoff {threshold:.6f}. "
        f"Both chosen on validation to match the app's sensitivity of {target:.1%}.\n"
    )
    print(table.round(3).to_string())


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit the frozen ResNet-18 image baseline.")
    parser.add_argument("--csv", type=Path, default=DATA_PATH, help="Assessment CSV.")
    parser.add_argument(
        "--images",
        type=Path,
        nargs="+",
        default=list(DEFAULT_IMAGE_DIRS),
        help="Directories of HAM10000 JPEGs. Defaults to both Downloads folders.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Photos per forward pass.")
    parser.add_argument("--reextract", action="store_true", help="Ignore the feature cache.")
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Fine-tuned ResNet-18 checkpoint. ImageNet weights when omitted.",
    )
    return parser.parse_args()


def _feature_cache(checkpoint_path: Path | None) -> Path:
    if checkpoint_path is None:
        return FEATURE_CACHE
    return OUTPUT_DIR / f"resnet18_features_{checkpoint_path.stem}.npz"


def _checkpoint_stamp(checkpoint_path: Path | None) -> str | None:
    if checkpoint_path is None:
        return None
    stat = checkpoint_path.stat()
    return f"{checkpoint_path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}"


def _read_cache(image_ids: list[str], cache_path: Path, stamp: str | None) -> np.ndarray | None:
    if not cache_path.exists():
        return None
    stored = np.load(cache_path, allow_pickle=False)
    if stored["image_id"].astype(str).tolist() != image_ids:
        return None
    if stamp is not None:
        saved = stored["stamp"].item() if "stamp" in stored.files else None
        if saved != stamp:
            return None
    return stored["features"]


def _feature_extractor(checkpoint_path: Path | None):
    """Build a frozen ResNet-18 that returns the 512-d pooled vector.

    Args:
        checkpoint_path: Fine-tuned weights. ImageNet weights when omitted.

    Returns:
        The model and the ImageNet resize-and-normalize transform.
    """
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=None if checkpoint_path else weights)
    model.fc = torch.nn.Identity()
    if checkpoint_path is None:
        return model, weights.transforms()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    state = {key: value for key, value in state.items() if not str(key).startswith("fc.")}
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint does not match ResNet-18. "
            f"Missing {incompatible.missing_keys[:5]}, unexpected {incompatible.unexpected_keys[:5]}."
        )
    print(f"  loaded weights from {checkpoint_path}.")
    return model, weights.transforms()


def _torch_device(torch) -> object:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _truth(lesions: pd.DataFrame) -> np.ndarray:
    return lesions[TARGET_COLUMN].map(needs_clinician).to_numpy()


def _action_risk(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    probabilities = model.predict_proba(features)
    classes = list(model.classes_)
    return probabilities[:, [classes.index(name) for name in ACTION_CLASSES]].sum(axis=1)


if __name__ == "__main__":
    main()
