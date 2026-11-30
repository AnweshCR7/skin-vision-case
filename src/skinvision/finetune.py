"""Fine-tune ResNet-18 on the training lesions.

The photos, the lesion split, and the image transform are the same ones the
image baseline uses. Only training photos update the weights. Validation stays
unused here so it can still choose the decision cutoff. The saved checkpoint
is a ResNet-18 state dict. ``image_baseline --checkpoint-path`` drops the
classification layer and embeds photos with the remaining weights.

Run:

    uv run python -m skinvision.finetune
    uv run tensorboard --logdir outputs/tensorboard
    uv run python -m skinvision.image_baseline --checkpoint-path outputs/resnet18_finetuned.pt
"""

import argparse
from pathlib import Path

import pandas as pd

from skinvision.config import DATA_PATH, DX_CLASSES, OUTPUT_DIR, SPLIT_SEED, TARGET_COLUMN
from skinvision.data import clean_assessments, load_assessments_csv, to_lesion_table
from skinvision.image_baseline import DEFAULT_IMAGE_DIRS, _torch_device, resolve_image_paths
from skinvision.split import assign_split, split_lesions

DEFAULT_CHECKPOINT = OUTPUT_DIR / "resnet18_finetuned.pt"
DEFAULT_LOG_DIR = OUTPUT_DIR / "tensorboard"


def training_photos(csv_path: Path, roots: list[Path]) -> pd.DataFrame:
    """Return one row per photo whose lesion is in the training split.

    Args:
        csv_path: Assessment CSV.
        roots: Directories of HAM10000 JPEGs.

    Returns:
        Training photos with ``image_path`` and ``dx``.
    """
    images = clean_assessments(load_assessments_csv(csv_path))
    images = images.assign(image_path=resolve_image_paths(images["image_id"], roots))
    lesions = to_lesion_table(images.drop(columns=["image_path"]))
    lesions = assign_split(lesions, split_lesions(lesions))
    train_ids = set(lesions.loc[lesions["split"] == "train", "lesion_id"])
    photos = images[images["lesion_id"].isin(train_ids)].reset_index(drop=True)
    missing = [name for name in DX_CLASSES if name not in set(photos[TARGET_COLUMN])]
    if missing:
        raise RuntimeError(f"Training photos are missing diagnoses: {missing}")
    return photos


def class_weights(photos: pd.DataFrame) -> list[float]:
    """Return balanced weights in ``DX_CLASSES`` order.

    Args:
        photos: Training photos with a ``dx`` column.

    Returns:
        One weight per diagnosis. A rarer diagnosis gets a larger weight.
    """
    counts = photos[TARGET_COLUMN].value_counts()
    total = len(photos)
    return [total / (len(DX_CLASSES) * int(counts[name])) for name in DX_CLASSES]


def fit_resnet(
    photos: pd.DataFrame,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    max_batches: int | None,
    checkpoint_path: Path,
    log_dir: Path = DEFAULT_LOG_DIR,
) -> Path:
    """Fine-tune ImageNet ResNet-18 and save its weights.

    Batch loss, epoch loss, and training accuracy are written for TensorBoard.

    Args:
        photos: Training photos from ``training_photos``.
        epochs: Passes over those photos.
        batch_size: Photos per update.
        learning_rate: Adam step size for every layer.
        max_batches: Stop each epoch after this many batches. All batches when omitted.
        checkpoint_path: Where the state dict is written.
        log_dir: TensorBoard event directory.

    Returns:
        The checkpoint path.
    """
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torch.utils.tensorboard import SummaryWriter
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.DEFAULT
    transform = weights.transforms()
    label_index = {name: index for index, name in enumerate(DX_CLASSES)}
    paths = photos["image_path"].tolist()
    labels = [label_index[name] for name in photos[TARGET_COLUMN].tolist()]

    class _LabeledPhotos(Dataset):
        def __len__(self) -> int:
            return len(paths)

        def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
            with Image.open(paths[index]) as image:
                return transform(image.convert("RGB")), labels[index]

    generator = torch.Generator()
    generator.manual_seed(SPLIT_SEED)
    loader = DataLoader(
        _LabeledPhotos(),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    device = _torch_device(torch)
    model = resnet18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, len(DX_CLASSES))
    model.to(device)
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights(photos), dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    print(
        f"Fine-tuning ResNet-18 on {len(photos):,} training photos, "
        f"device {device}, epochs {epochs}, batch size {batch_size}."
    )
    print(f"TensorBoard logs in {log_dir}. View them with: uv run tensorboard --logdir {log_dir}")
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    model.train()
    step = 0
    try:
        for epoch in range(1, epochs + 1):
            seen = 0
            correct = 0
            total_loss = 0.0
            for batch_number, (batch, target) in enumerate(loader, start=1):
                if max_batches is not None and batch_number > max_batches:
                    break
                batch = batch.to(device)
                target = target.to(device)
                optimizer.zero_grad()
                logits = model(batch)
                loss = loss_fn(logits, target)
                loss.backward()
                optimizer.step()
                step += 1
                batch_loss = float(loss.detach())
                seen += len(batch)
                correct += int((logits.detach().argmax(dim=1) == target).sum())
                total_loss += batch_loss * len(batch)
                writer.add_scalar("loss/train_batch", batch_loss, step)
                if batch_number == 1 or batch_number % 25 == 0:
                    print(f"  epoch {epoch} batch {batch_number}: {seen:,} photos", flush=True)
            epoch_loss = total_loss / seen
            epoch_accuracy = correct / seen
            writer.add_scalar("loss/train_epoch", epoch_loss, epoch)
            writer.add_scalar("accuracy/train_epoch", epoch_accuracy, epoch)
            writer.add_scalar("learning_rate", learning_rate, epoch)
            print(
                f"Epoch {epoch}: mean loss {epoch_loss:.4f}, "
                f"accuracy {epoch_accuracy:.3f} on {seen:,} photos."
            )
    finally:
        writer.flush()
        writer.close()

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(
        {"architecture": "resnet18", "classes": list(DX_CLASSES), "state_dict": cpu_state},
        checkpoint_path,
    )
    print(f"Wrote {checkpoint_path}.")
    return checkpoint_path


def main() -> None:
    """Fine-tune on the training photos and save the checkpoint."""
    args = _parse_args()
    photos = training_photos(args.csv, args.images)
    fit_resnet(
        photos,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_batches=args.max_batches,
        checkpoint_path=args.checkpoint,
        log_dir=args.log_dir,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ResNet-18 on the training lesions.")
    parser.add_argument("--csv", type=Path, default=DATA_PATH, help="Assessment CSV.")
    parser.add_argument(
        "--images",
        type=Path,
        nargs="+",
        default=list(DEFAULT_IMAGE_DIRS),
        help="Directories of HAM10000 JPEGs. Defaults to both Downloads folders.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Passes over the training photos.")
    parser.add_argument("--batch-size", type=int, default=64, help="Photos per update.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate.")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Stop each epoch after this many batches. Used for a short check.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="Where the trained weights are written.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="TensorBoard event directory.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
