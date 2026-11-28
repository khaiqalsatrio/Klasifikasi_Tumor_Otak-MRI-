"""Dataset, transformasi citra, stratified split, dan class weight."""

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    NUM_WORKERS,
    SEED,
    TEST_DIR,
    TRAIN_DIR,
    VAL_SPLIT,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_transforms(
    image_size: int = IMAGE_SIZE,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Membuat transformasi untuk train (dengan augmentasi) dan val/test (tanpa augmentasi)."""
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomRotation(degrees=15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, eval_transform


class BrainTumorDataset(Dataset):
    """Dataset PyTorch untuk citra MRI tumor otak 4 kelas."""

    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        # Konversi ke RGB agar citra grayscale/RGBA seragam 3 channel
        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def _collect_samples(
    root_dir: Path,
    class_names: List[str] = CLASS_NAMES,
    deduplicate: bool = False,
) -> List[Tuple[Path, int]]:
    """Mengumpulkan daftar (path, label_idx) dari direktori kelas."""
    samples: List[Tuple[Path, int]] = []
    seen_hashes: set[str] = set()

    for label_idx, cls_name in enumerate(class_names):
        cls_dir = root_dir / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Direktori kelas tidak ditemukan: {cls_dir}")

        for img_path in sorted(cls_dir.iterdir()):
            if not (img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS):
                continue

            if deduplicate:
                file_hash = hashlib.md5(img_path.read_bytes()).hexdigest()
                if file_hash in seen_hashes:
                    continue
                seen_hashes.add(file_hash)

            samples.append((img_path, label_idx))

    return samples


def compute_class_weights(
    labels: List[int],
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """Menghitung class weight seimbang untuk CrossEntropyLoss."""
    classes = np.arange(num_classes)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=np.array(labels),
    )
    return torch.tensor(weights, dtype=torch.float32)


def get_dataloaders(
    train_dir: Path = TRAIN_DIR,
    test_dir: Path = TEST_DIR,
    batch_size: int = BATCH_SIZE,
    val_split: float = VAL_SPLIT,
    num_workers: int = NUM_WORKERS,
    seed: int = SEED,
    deduplicate: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """Menyiapkan DataLoader train, val (stratified 15%), test, serta class weights."""
    all_train_samples = _collect_samples(train_dir, deduplicate=deduplicate)
    test_samples = _collect_samples(test_dir, deduplicate=False)

    train_labels_all = [label for _, label in all_train_samples]
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_split, random_state=seed
    )
    train_idx, val_idx = next(splitter.split(all_train_samples, train_labels_all))

    train_samples = [all_train_samples[i] for i in train_idx]
    val_samples = [all_train_samples[i] for i in val_idx]

    train_transform, eval_transform = get_transforms()

    train_dataset = BrainTumorDataset(train_samples, transform=train_transform)
    val_dataset = BrainTumorDataset(val_samples, transform=eval_transform)
    test_dataset = BrainTumorDataset(test_samples, transform=eval_transform)

    train_labels = [label for _, label in train_samples]
    class_weights = compute_class_weights(train_labels)

    pin_memory = torch.cuda.is_available()
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader, class_weights
