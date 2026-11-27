"""Лабораторная №1: CNN, CIFAR-10 с диска, независимые train/val/test и визуализация."""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.runtime import get_device, save_json, seed_everything
from download_dataset import prepare_dataset_on_disk
from dataset import get_dataloaders
from model import get_model
from train import train_model
from evaluate import evaluate_checkpoint
from visualize import plot_training_history


def experiment_config(images_dir, model_name, epochs, batch_size, lr, seed):
    dataset = Path(images_dir).resolve()
    manifest = dataset / 'dataset_metadata.csv'
    project = Path(__file__).resolve().parents[1]
    dataset_path = dataset.relative_to(project) if dataset.is_relative_to(project) else dataset
    return {'protocol_version': 2, 'dataset': dataset_path.as_posix(),
            'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
            'model': model_name, 'epochs': epochs, 'batch_size': batch_size,
            'lr': lr, 'seed': seed, 'val_fraction': 0.2}


def run_lab1(data_dir='lab1/data',
             results_dir='lab1/results', model_name='custom_cnn',
             epochs=15, batch_size=64, lr=1e-3, limit_train=None, limit_test=None,
             seed=42, device_name='auto'):
    seed_everything(seed)
    images_dir, _ = prepare_dataset_on_disk(data_dir, limit_train, limit_test)
    config = experiment_config(images_dir, model_name, epochs, batch_size, lr, seed)
    train_loader, val_loader, _, classes = get_dataloaders(images_dir, batch_size, seed=seed)
    device = get_device(device_name)
    model = get_model(model_name, len(classes))
    print(f'ЛР1: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, устройство={device}')
    history, _ = train_model(model, train_loader, val_loader, epochs, lr,
                             checkpoint_dir=results_dir, device=device)
    plot_training_history(history, str(Path(results_dir) / 'training_curves.png'))
    metrics = evaluate_checkpoint(str(Path(results_dir) / 'best_model.pth'), images_dir,
                                  results_dir, model_name, batch_size, device=device)
    save_json(Path(results_dir) / 'experiment_config.json', config)
    print(f'ЛР1: test accuracy = {metrics["test_acc"]:.2%}')
    return history, metrics


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--model', choices=['custom_cnn', 'resnet'], default='custom_cnn')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    p.add_argument('--data_dir', default='lab1/data')
    p.add_argument('--results_dir', default='lab1/results')
    p.add_argument('--quick', action='store_true', help='2000 train + 500 test')
    a = p.parse_args()
    run_lab1(a.data_dir, a.results_dir, a.model, a.epochs, a.batch_size, a.lr,
             2000 if a.quick else None, 500 if a.quick else None, a.seed, a.device)
