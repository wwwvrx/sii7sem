import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any
import torch
import torch.nn as nn
from sklearn.metrics import classification_report

from dataset import get_dataloaders
from model import get_model
from train import get_device, validate
from visualize import (
    plot_confusion_matrix,
    visualize_predictions,
    visualize_top_errors
)


def evaluate_checkpoint(
    checkpoint_path: str,
    data_dir: str,
    results_dir: str,
    model_name: str = "custom_cnn",
    batch_size: int = 64,
    device=None
) -> Dict[str, Any]:
    device = get_device() if device is None else torch.device(device)
    print(f"[*] Оценка модели на устройстве: {device}")

    _, _, test_loader, class_names = get_dataloaders(
        dataset_dir=data_dir,
        batch_size=batch_size
    )

    model = get_model(model_name=model_name, num_classes=len(class_names))
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, all_preds, all_labels = validate(model, test_loader, criterion, device)

    report = classification_report(all_labels, all_preds, labels=list(range(len(class_names))), target_names=class_names, output_dict=True, zero_division=0)
    report_text = classification_report(all_labels, all_preds, labels=list(range(len(class_names))), target_names=class_names, zero_division=0)

    print("\n" + "="*65)
    print("           РЕЗУЛЬТАТЫ ТЕСТИРОВАНИЯ МОДЕЛИ")
    print("="*65)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc*100:.2f}%\n")
    print(report_text)
    print("="*65 + "\n")

    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)

    with open(res_path / "evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_acc*100:.2f}%\n\n")
        f.write(report_text)

    print("[*] Построение визуализаций результатов классификации...")
    plot_confusion_matrix(
        y_true=all_labels,
        y_pred=all_preds,
        class_names=class_names,
        save_path=str(res_path / "confusion_matrix.png")
    )

    visualize_predictions(
        model=model,
        dataloader=test_loader,
        class_names=class_names,
        num_samples=16,
        save_path=str(res_path / "classification_samples.png"),
        device=str(device)
    )

    visualize_top_errors(
        model=model,
        dataloader=test_loader,
        class_names=class_names,
        num_errors=6,
        save_path=str(res_path / "top_errors_analysis.png"),
        device=str(device)
    )

    metrics = {"test_loss": test_loss, "test_acc": test_acc, "report": report}
    with open(res_path / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Оценка качества классификатора")
    parser.add_argument("--checkpoint", type=str, default="lab1/results/best_model.pth")
    parser.add_argument("--data_dir", type=str, default="lab1/data/cifar10_images")
    parser.add_argument("--results_dir", type=str, default="lab1/results")
    parser.add_argument("--model", type=str, default="custom_cnn")
    args = parser.parse_args()

    evaluate_checkpoint(args.checkpoint, args.data_dir, args.results_dir, args.model)
