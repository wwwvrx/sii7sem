"""ЛР4: U-Net на Penn-Fudan, метрики IoU/Dice и примеры сегментации."""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.runtime import get_device, seed_everything, save_json
from dataset import prepare_dataset, split_pairs, SegmentationDataset, DATA_URL
from model import UNet, segmentation_loss, binary_metrics


def epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    loss_sum, count = 0., 0
    tp = fp = fn = tn = 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, masks in tqdm(loader, desc='Train' if optimizer else 'Evaluate', leave=False):
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss = segmentation_loss(logits, masks)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item()*len(images)
            count += len(images)
            pred, truth = logits.detach() >= 0, masks.bool()
            tp += (pred & truth).sum().item()
            fp += (pred & ~truth).sum().item()
            fn += (~pred & truth).sum().item()
            tn += (~pred & ~truth).sum().item()
    return {'loss': loss_sum/count, **binary_metrics(tp, fp, fn, tn)}


@torch.no_grad()
def plot_predictions(model, dataset, device, path, count=6):
    model.eval()
    count = min(count, len(dataset))
    fig, axes = plt.subplots(count, 4, figsize=(12, count*3), squeeze=False)
    for i in range(count):
        image, truth = dataset[i]
        pred = model(image.unsqueeze(0).to(device))[0, 0].sigmoid().cpu().numpy() >= 0.5
        rgb = image.permute(1, 2, 0).numpy()
        axes[i, 0].imshow(rgb)
        axes[i, 1].imshow(truth[0], cmap='gray', vmin=0, vmax=1)
        axes[i, 2].imshow(pred, cmap='gray', vmin=0, vmax=1)
        overlay = rgb.copy()
        overlay[pred] = overlay[pred]*0.55 + [0.45, 0., 0.]
        axes[i, 3].imshow(overlay)
        for j, title in enumerate(['Изображение', 'Истинная маска', 'Предсказанная маска', 'Наложение']):
            axes[i, j].axis('off')
            if i == 0:
                axes[i, j].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_dir', default='lab4/data')
    p.add_argument('--results_dir', default='lab4/results')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--image_size', type=int, help='По умолчанию 256; в quick — 128')
    p.add_argument('--base_channels', type=int, default=16)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    p.add_argument('--quick', action='store_true', help='60 случайных изображений, размер 128')
    a = p.parse_args()
    a.image_size = a.image_size or (128 if a.quick else 256)
    if min(a.epochs, a.batch_size, a.base_channels) < 1 or a.image_size < 16:
        p.error('Параметры должны быть положительными, image_size >= 16')
    seed_everything(a.seed)
    pairs = prepare_dataset(a.data_dir)
    splits = split_pairs(pairs, a.seed, 60 if a.quick else None)
    datasets = [SegmentationDataset(part, a.image_size, augment=i == 0) for i, part in enumerate(splits)]
    loaders = [DataLoader(ds, batch_size=a.batch_size, shuffle=(i == 0),
                           generator=torch.Generator().manual_seed(a.seed)) for i, ds in enumerate(datasets)]
    device = get_device(a.device)
    config = {'base_channels': a.base_channels}
    model = UNet(**config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    out = Path(a.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / 'data_split.json', {name: [pair[0].name for pair in part]
              for name, part in zip(('train', 'validation', 'test'), splits)})
    print(f'ЛР4: размеры train/val/test = {[len(ds) for ds in datasets]}, устройство {device}')
    best_dice, history = -1., {'train_loss': [], 'val_loss': [], 'val_iou': [], 'val_dice': []}
    for i in range(a.epochs):
        train_metrics = epoch(model, loaders[0], device, optimizer)
        val_metrics = epoch(model, loaders[1], device)
        history['train_loss'].append(train_metrics['loss'])
        for key in ('loss', 'iou', 'dice'):
            history['val_'+key].append(val_metrics[key])
        print(f'Эпоха {i+1}: train loss={train_metrics["loss"]:.4f}, val IoU={val_metrics["iou"]:.4f}, Dice={val_metrics["dice"]:.4f}')
        if val_metrics['dice'] > best_dice:
            best_dice = val_metrics['dice']
            torch.save({'model_state_dict': model.state_dict(), 'model_config': config,
                        'image_size': a.image_size, 'epoch': i+1}, out / 'best_model.pth')
    checkpoint = torch.load(out / 'best_model.pth', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    metrics = epoch(model, loaders[2], device)
    metrics['best_epoch'] = checkpoint['epoch']
    save_json(out / 'evaluation_metrics.json', metrics)
    save_json(out / 'training_history.json', history)
    save_json(out / 'experiment_config.json', {**vars(a), 'source_url': DATA_URL,
              'task': 'binary semantic segmentation: pedestrian vs background',
              'threshold': 0.5, 'metric_averaging': 'micro over all test pixels'})
    plot_predictions(model, datasets[2], device, out / 'segmentation_samples.png')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key in ('train_loss', 'val_loss'):
        axes[0].plot(range(1, a.epochs+1), history[key], label=key)
    for key in ('val_iou', 'val_dice'):
        axes[1].plot(range(1, a.epochs+1), history[key], label=key)
    for ax in axes:
        ax.legend()
        ax.set_xlabel('Epoch')
    fig.tight_layout()
    fig.savefig(out / 'training_curves.png', dpi=160)
    plt.close(fig)
    (out / 'evaluation_report.txt').write_text(
        f'ЛР4: U-Net, Penn-Fudan\nTest IoU: {metrics["iou"]:.4f}\n'
        f'Test Dice: {metrics["dice"]:.4f}\nPixel accuracy: {metrics["pixel_accuracy"]:.4f}\n'
        f'Лучшая эпоха: {checkpoint["epoch"]}\nРазмер: {a.image_size}x{a.image_size}\n'
        'Номера экземпляров объединены в один класс «пешеход». Порог вероятности: 0.5.\n'
        'Маски масштабируются методом nearest, изображения — bilinear.\n'
        'Разделение по изображениям 70/15/15; выбор модели по validation Dice.\n'
        'Все метрики вычислены на уменьшенных масках, IoU и Dice — для foreground.\n', encoding='utf-8')
    print(metrics)


if __name__ == '__main__':
    main()
