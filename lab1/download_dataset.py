"""CIFAR-10: скачивание, стратифицированная подвыборка и сохранение PNG на диск."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10
from tqdm import tqdm

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']


def prepare_dataset_on_disk(data_dir, limit_train=None, limit_test=None):
    data_path = Path(data_dir)
    limits = [50000 if limit_train is None else min(limit_train, 50000),
              10000 if limit_test is None else min(limit_test, 10000)]
    if limits[0] < 50 or limits[1] < 10:
        raise ValueError('Нужно минимум 50 обучающих и 10 тестовых изображений')
    suffix = '' if limits == [50000, 10000] else f'_{limits[0]}_{limits[1]}'
    images_dir = data_path / ('cifar10_images' + suffix)
    csv_path = images_dir / 'dataset_metadata.csv'
    marker = images_dir / 'prepared.json'
    if marker.exists() and csv_path.exists():
        counts = [sum(1 for _ in (images_dir / split).glob('*/*.png'))
                  for split in ('train', 'test')]
        if counts == limits:
            return str(images_dir), str(csv_path)
    rows = []
    for split, limit in zip(('train', 'test'), limits):
        dataset = CIFAR10(root=str(data_path / '_cache_raw'), train=split == 'train', download=True)
        targets = np.asarray(dataset.targets)
        indices = []
        rng = np.random.default_rng(42)
        for label in range(10):
            count = limit // 10 + int(label < limit % 10)
            indices.extend(rng.permutation(np.flatnonzero(targets == label))[:count].tolist())
            (images_dir / split / CLASSES[label]).mkdir(parents=True, exist_ok=True)
        for index in tqdm(sorted(indices), desc=f'PNG {split}'):
            image, label = dataset[index]
            path = images_dir / split / CLASSES[label] / f'{index:05d}.png'
            image.save(path)
            rows.append({'filepath': str(path.relative_to(images_dir)), 'split': split,
                         'label': label, 'class_name': CLASSES[label]})
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['filepath', 'split', 'label', 'class_name'])
        writer.writeheader()
        writer.writerows(rows)
    marker.write_text(json.dumps({'train': limits[0], 'test': limits[1], 'sampling_seed': 42}))
    return str(images_dir), str(csv_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir', default='lab1/data')
    parser.add_argument('--limit_train', type=int)
    parser.add_argument('--limit_test', type=int)
    args = parser.parse_args()
    prepare_dataset_on_disk(args.data_dir, args.limit_train, args.limit_test)
