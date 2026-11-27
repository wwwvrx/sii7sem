import os
from pathlib import Path
from typing import Callable, Optional, Tuple, List
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
import torchvision.transforms as transforms


class DiskImageDataset(Dataset):
    """Ожидает структуру `root_dir/класс/изображение`."""

    def __init__(self, root_dir: str, transform: Optional[Callable] = None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Директория с датасетом не найдена на диске: {self.root_dir}")

        self.classes = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        self.samples: List[Tuple[Path, int]] = []
        valid_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

        for cls_name in self.classes:
            cls_dir = self.root_dir / cls_name
            cls_idx = self.class_to_idx[cls_name]
            for file_path in sorted(cls_dir.iterdir()):
                if file_path.suffix.lower() in valid_extensions:
                    self.samples.append((file_path, cls_idx))

        if len(self.samples) == 0:
            raise RuntimeError(f"В папке {self.root_dir} не найдено подходящих изображений!")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def get_default_transforms() -> Tuple[Callable, Callable]:
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    return train_transform, test_transform


def get_dataloaders(
    dataset_dir: str,
    batch_size: int = 64,
    train_transform: Optional[Callable] = None,
    test_transform: Optional[Callable] = None,
    num_workers: int = 0,
    seed: int = 42,
    val_fraction: float = 0.2
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """Validation выделяется из train стратифицированно и использует тестовые преобразования."""
    dataset_path = Path(dataset_dir)
    train_dir = dataset_path / "train"
    test_dir = dataset_path / "test"

    default_train_tf, default_test_tf = get_default_transforms()
    tf_train = train_transform if train_transform is not None else default_train_tf
    tf_test = test_transform if test_transform is not None else default_test_tf

    train_dataset = DiskImageDataset(root_dir=str(train_dir), transform=tf_train)
    test_dataset = DiskImageDataset(root_dir=str(test_dir), transform=tf_test)

    if train_dataset.classes != test_dataset.classes:
        raise ValueError("Наборы классов train и test должны совпадать")
    indices = list(range(len(train_dataset)))
    train_indices, val_indices = train_test_split(
        indices, test_size=val_fraction, random_state=seed,
        stratify=[label for _, label in train_dataset.samples]
    )
    val_dataset = DiskImageDataset(root_dir=str(train_dir), transform=tf_test)
    generator = torch.Generator().manual_seed(seed)
    # батч из одного примера несовместим с BatchNorm1d.
    if batch_size < 2:
        raise ValueError("batch_size должен быть >= 2")
    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        drop_last=(len(train_indices) % batch_size == 1),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(Subset(val_dataset, val_indices), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, train_dataset.classes
