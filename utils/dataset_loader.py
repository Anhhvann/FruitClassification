from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets


def create_dataloader(path, transform, batch_size=32, shuffle=True, num_workers=2):
    """Create ImageFolder + DataLoader like the reference project."""

    dataset = datasets.ImageFolder(
        root=path,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )

    return dataset, loader


def resolve_dataset_paths(dataset_root):
    root = Path(dataset_root)
    train_path = root / "train"
    val_path = root / "validation"
    test_path = root / "test"

    if not train_path.exists():
        raise FileNotFoundError(f"Missing train folder: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Missing validation folder: {val_path}")

    return train_path, val_path, test_path if test_path.exists() else None


def class_distribution(dataset):
    counts = {class_name: 0 for class_name in dataset.classes}
    for _, label in dataset.samples:
        counts[dataset.classes[label]] += 1
    return counts
