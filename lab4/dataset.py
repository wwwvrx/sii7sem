from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets.utils import download_and_extract_archive
from torchvision.transforms import functional as TF

DATA_URL = 'https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip'


def prepare_dataset(data_dir):
    root = Path(data_dir) / 'PennFudanPed'
    images = sorted((root / 'PNGImages').glob('*.png'))
    masks = sorted((root / 'PedMasks').glob('*_mask.png'))
    if len(images) != 170 or len(masks) != 170:
        download_and_extract_archive(DATA_URL, download_root=str(data_dir), filename='PennFudanPed.zip')
    pairs = []
    for image in sorted((root / 'PNGImages').glob('*.png')):
        mask = root / 'PedMasks' / f'{image.stem}_mask.png'
        if not mask.exists():
            raise FileNotFoundError(f'Нет маски: {mask}')
        pairs.append((image, mask))
    if len(pairs) != 170:
        raise RuntimeError(f'Ожидалось 170 пар Penn-Fudan, найдено {len(pairs)}')
    return pairs


def split_pairs(pairs, seed=42, limit=None):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(pairs))
    if limit is not None:
        indices = indices[:limit]
    n_train, n_val = int(0.7*len(indices)), int(0.15*len(indices))
    if min(n_train, n_val, len(indices)-n_train-n_val) < 1:
        raise ValueError('Недостаточно изображений для train/val/test')
    return [[pairs[i] for i in part] for part in
            (indices[:n_train], indices[n_train:n_train+n_val], indices[n_train+n_val:])]


class SegmentationDataset(Dataset):
    def __init__(self, pairs, image_size=256, augment=False):
        self.pairs, self.image_size, self.augment = pairs, image_size, augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as source:
            image = source.convert('RGB').resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        with Image.open(mask_path) as source:
            # положительные значения обозначают отдельных пешеходов.
            mask = Image.fromarray((np.asarray(source) > 0).astype(np.uint8))
        mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
        if self.augment and torch.rand(()).item() < 0.5:
            image, mask = TF.hflip(image), TF.hflip(mask)
        return TF.to_tensor(image), torch.from_numpy(np.array(mask, dtype=np.float32)).unsqueeze(0)
