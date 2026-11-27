from pathlib import Path
from typing import Optional, List
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from augmentations import get_individual_augmentations, get_standard_augmented_transforms


def visualize_augmentation_gallery(
    sample_image_paths: List[str],
    save_path: Optional[str] = "lab2/results/augmentation_gallery.png"
):
    """Строки соответствуют исходным изображениям, столбцы — преобразованиям."""
    aug_dict = get_individual_augmentations()
    n_samples = len(sample_image_paths)
    n_augs = len(aug_dict)

    fig, axes = plt.subplots(n_samples, n_augs, figsize=(n_augs * 2.3, n_samples * 2.3))
    if n_samples == 1:
        axes = np.array([axes])

    for row_idx, img_path in enumerate(sample_image_paths):
        orig_img = Image.open(img_path).convert("RGB")
        cls_name = Path(img_path).parent.name

        for col_idx, (aug_name, transform) in enumerate(aug_dict.items()):
            ax = axes[row_idx, col_idx]

            aug_img = transform(orig_img)

            ax.imshow(aug_img)
            ax.axis("off")

            if row_idx == 0:
                ax.set_title(aug_name, fontsize=10, fontweight="bold", pad=6)

            if col_idx == 0:
                ax.text(-0.2, 0.5, cls_name, transform=ax.transAxes,
                        fontsize=11, fontweight="bold", va="center", ha="right")

    plt.suptitle("Наглядная демонстрация методов аугментации изображений",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"[✓] Галерея методов аугментации сохранена в: {save_path}")
    plt.close()


def visualize_random_augmented_stream(
    image_path: str,
    n_variants: int = 8,
    save_path: Optional[str] = "lab2/results/augmented_stream.png"
):
    from augmentations import CIFAR_MEAN, CIFAR_STD

    orig_img = Image.open(image_path).convert("RGB")
    train_tf, _ = get_standard_augmented_transforms()

    if n_variants < 1:
        raise ValueError("Нужно хотя бы одно изображение")
    rows = int(np.ceil(n_variants / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(12, 3*rows))
    axes = axes.flatten()

    for i in range(n_variants):
        ax = axes[i]
        tensor_img = train_tf(orig_img)
        img_np = tensor_img.numpy().transpose((1, 2, 0))
        img_np = img_np * np.array(CIFAR_STD) + np.array(CIFAR_MEAN)
        img_np = np.clip(img_np, 0, 1)

        ax.imshow(img_np)
        ax.set_title(f"Вариант #{i+1}", fontsize=10)
        ax.axis("off")

    for ax in axes[n_variants:]:
        ax.axis("off")
    cls_name = Path(image_path).parent.name
    plt.suptitle(f"Стохастическая аугментация одного образца ('{cls_name}') при обучении",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"[✓] Поток вариантов аугментации сохранён в: {save_path}")
    plt.close()
