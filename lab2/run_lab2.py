"""ЛР2: реальный парный эксперимент с аугментацией и без неё."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lab1'))
from common.runtime import get_device, seed_everything, save_json
from run_lab1 import run_lab1, experiment_config
from download_dataset import prepare_dataset_on_disk
from dataset import get_dataloaders
from model import get_model
from train import train_model
from evaluate import evaluate_checkpoint
from visualize import plot_training_history
from augmentations import get_standard_augmented_transforms, get_advanced_augmented_transforms
from visualize_aug import visualize_augmentation_gallery, visualize_random_augmented_stream
from compare import plot_comparison


def run_lab2(data_dir='lab1/data',
             lab1_results_dir='lab1/results',
             lab2_results_dir='lab2/results', model_name='custom_cnn',
             epochs=15, batch_size=64, lr=1e-3, aug_level='standard',
             limit_train=None, limit_test=None, seed=42, device_name='auto'):
    images_dir, _ = prepare_dataset_on_disk(data_dir, limit_train, limit_test)
    config = experiment_config(images_dir, model_name, epochs, batch_size, lr, seed)
    base = Path(lab1_results_dir)
    required = ['experiment_config.json', 'training_history.json', 'evaluation_metrics.json', 'best_model.pth']
    reuse = all((base / f).exists() for f in required)
    if reuse:
        reuse = json.loads((base / 'experiment_config.json').read_text()) == config
    if not reuse:
        print('Обучение реальной базовой модели с теми же данными и параметрами…')
        run_lab1(data_dir, lab1_results_dir, model_name, epochs, batch_size, lr,
                 limit_train, limit_test, seed, device_name)
    base_history = json.loads((base / 'training_history.json').read_text())
    base_metrics = json.loads((base / 'evaluation_metrics.json').read_text())
    out = Path(lab2_results_dir)
    samples = [str(next(folder.glob('*.png'))) for folder in sorted((Path(images_dir) / 'train').iterdir())
               if folder.is_dir() and any(folder.glob('*.png'))][:4]
    visualize_augmentation_gallery(samples, str(out / 'augmentation_gallery.png'))
    visualize_random_augmented_stream(samples[0], save_path=str(out / 'augmented_stream.png'))
    # сбрасываем seed после построения галереи, чтобы обе модели стартовали с одинаковыми весами.
    seed_everything(seed)
    factory = get_advanced_augmented_transforms if aug_level == 'advanced' else get_standard_augmented_transforms
    train_tf, test_tf = factory()
    train_loader, val_loader, _, classes = get_dataloaders(
        images_dir, batch_size, train_tf, test_tf, seed=seed)
    model = get_model(model_name, len(classes))
    device = get_device(device_name)
    history, _ = train_model(model, train_loader, val_loader, epochs, lr,
                             checkpoint_dir=lab2_results_dir, device=device)
    plot_training_history(history, str(out / 'training_curves.png'))
    metrics = evaluate_checkpoint(str(out / 'best_model.pth'), images_dir, lab2_results_dir,
                                  model_name, batch_size, device=device)
    config['augmentation'] = aug_level
    save_json(out / 'experiment_config.json', config)
    plot_comparison(base_history, history, base_metrics['test_acc'], metrics['test_acc'],
                    lab2_results_dir, aug_level=aug_level)
    print(f'Изменение test accuracy: {(metrics["test_acc"] - base_metrics["test_acc"])*100:+.2f} п.п.')
    return history, metrics


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--model', choices=['custom_cnn', 'resnet'], default='custom_cnn')
    p.add_argument('--aug_level', choices=['standard', 'advanced'], default='standard')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    p.add_argument('--data_dir', default='lab1/data')
    p.add_argument('--lab1_results_dir', default='lab1/results')
    p.add_argument('--results_dir', default='lab2/results')
    p.add_argument('--quick', action='store_true')
    a = p.parse_args()
    run_lab2(a.data_dir, a.lab1_results_dir, a.results_dir, a.model, a.epochs, a.batch_size,
             a.lr, a.aug_level, 2000 if a.quick else None, 500 if a.quick else None, a.seed, a.device)
