import os
from pathlib import Path
from typing import Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
import seaborn as sns


CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465])
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616])


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Вход — нормализованный тензор CHW, выход — массив HWC в диапазоне [0, 1]."""
    img = tensor.detach().cpu().numpy().transpose((1, 2, 0))
    img = img * CIFAR_STD + CIFAR_MEAN
    img = np.clip(img, 0, 1)
    return img


def plot_training_history(history: Dict[str, List[float]], save_path: Optional[str] = None):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, history["train_loss"], "b-o", label="Обучение (Train Loss)")
    ax1.plot(epochs, history["val_loss"], "r--s", label="Валидация (Val Loss)")
    ax1.set_title("Динамика функции потерь (Cross-Entropy Loss)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Эпоха", fontsize=11)
    ax1.set_ylabel("Loss", fontsize=11)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=10)

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], "b-o", label="Обучение (Train Acc)")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], "g--^", label="Валидация (Val Acc)")
    ax2.set_title("Динамика точности (Accuracy, %)", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Эпоха", fontsize=11)
    ax2.set_ylabel("Точность (%)", fontsize=11)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=10)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"[✓] График обучения сохранён в: {save_path}")
    plt.close()


def visualize_predictions(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    class_names: List[str],
    num_samples: int = 16,
    save_path: Optional[str] = None,
    device: str = "cpu"
):
    model.eval()
    device = torch.device(device)
    model.to(device)

    images_list, labels_list, preds_list, confs_list = [], [], [], []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            probabilities = F.softmax(outputs, dim=1)
            confs, preds = torch.max(probabilities, dim=1)

            for i in range(images.size(0)):
                if len(images_list) < num_samples:
                    images_list.append(images[i].cpu())
                    labels_list.append(labels[i].item())
                    preds_list.append(preds[i].item())
                    confs_list.append(confs[i].item())
                else:
                    break
            if len(images_list) >= num_samples:
                break

    num_samples = min(num_samples, len(images_list))
    if num_samples == 0:
        raise ValueError("Нет изображений для визуализации")
    rows = int(np.ceil(np.sqrt(num_samples)))
    cols = int(np.ceil(num_samples / rows))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2))
    axes = np.array(axes).reshape(-1)

    for idx in range(num_samples):
        ax = axes[idx]
        img = denormalize_image(images_list[idx])
        true_label = class_names[labels_list[idx]]
        pred_label = class_names[preds_list[idx]]
        confidence = confs_list[idx] * 100

        ax.imshow(img)
        ax.axis("off")

        is_correct = (labels_list[idx] == preds_list[idx])
        if is_correct:
            color = "#008800"
            title = f"✓ {pred_label}\n({confidence:.1f}%)"
        else:
            color = "#CC0000"
            title = f"✗ {pred_label} ({confidence:.1f}%)\n[Истина: {true_label}]"

        ax.set_title(title, fontsize=10, fontweight="bold", color=color, pad=4)

    for idx in range(num_samples, len(axes)):
        axes[idx].axis("off")

    plt.suptitle("Примеры результатов классификации (зелёный = верно, красный = ошибка)",
                 fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"[✓] Примеры классификации сохранены в: {save_path}")
    plt.close()


def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    save_path: Optional[str] = None
):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    # после нормализации по строкам диагональ показывает recall каждого класса.
    cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1)[:, np.newaxis], 1)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Доля от истинного класса"}
    )
    plt.title("Нормализованная матрица ошибок (Confusion Matrix)", fontsize=13, fontweight="bold")
    plt.xlabel("Предсказанный класс", fontsize=11)
    plt.ylabel("Истинный класс", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"[✓] Матрица ошибок сохранена в: {save_path}")
    plt.close()


def visualize_top_errors(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    class_names: List[str],
    num_errors: int = 6,
    save_path: Optional[str] = None,
    device: str = "cpu"
):
    """Ранжирует ошибки по вероятности ошибочно предсказанного класса."""
    model.eval()
    device = torch.device(device)
    model.to(device)

    all_errors = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            probabilities = F.softmax(outputs, dim=1)
            confs, preds = torch.max(probabilities, dim=1)

            for i in range(images.size(0)):
                if preds[i].item() != labels[i].item():
                    all_errors.append({
                        "image": images[i].cpu(),
                        "true_idx": labels[i].item(),
                        "pred_idx": preds[i].item(),
                        "confidence": confs[i].item(),
                        "probs": probabilities[i].cpu().numpy()
                    })

    if not all_errors:
        print("[*] Модель не совершила ошибок на этой выборке!")
        return

    all_errors.sort(key=lambda x: x["confidence"], reverse=True)
    selected = all_errors[:num_errors]

    fig, axes = plt.subplots(len(selected), 2, figsize=(10, len(selected) * 2.4))
    if len(selected) == 1:
        axes = np.array([axes])

    for idx, err in enumerate(selected):
        img_ax = axes[idx, 0]
        bar_ax = axes[idx, 1]

        img = denormalize_image(err["image"])
        img_ax.imshow(img)
        img_ax.axis("off")
        true_name = class_names[err["true_idx"]]
        pred_name = class_names[err["pred_idx"]]
        img_ax.set_title(f"Истина: {true_name}\nПредсказано: {pred_name} ({err['confidence']*100:.1f}%)",
                         fontsize=10, color="#CC0000", fontweight="bold")

        probs = err["probs"]
        top3_indices = np.argsort(probs)[-3:][::-1]
        top3_names = [class_names[i] for i in top3_indices]
        top3_values = [probs[i] * 100 for i in top3_indices]

        colors = ["#CC0000" if i == err["pred_idx"] else "#888888" for i in top3_indices]
        bar_ax.barh(top3_names[::-1], top3_values[::-1], color=colors[::-1])
        bar_ax.set_xlim(0, 100)
        bar_ax.set_xlabel("Вероятность (%)", fontsize=9)
        bar_ax.grid(axis="x", linestyle=":", alpha=0.6)

    plt.suptitle("Анализ наиболее уверенных ошибок модели (Top Errors)",
                 fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"[✓] Анализ ошибок сохранён в: {save_path}")
    plt.close()
