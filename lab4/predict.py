"""Применение обученной U-Net к отдельному изображению, сохранение бинарной PNG-маски."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.runtime import get_device
from model import UNet


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image')
    p.add_argument('--checkpoint', default='lab4/results/best_model.pth')
    p.add_argument('--output', default='lab4/results/predicted_mask.png')
    p.add_argument('--device', default='auto')
    a = p.parse_args()
    device = get_device(a.device)
    checkpoint = torch.load(a.checkpoint, map_location=device, weights_only=True)
    model = UNet(**checkpoint['model_config']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    with Image.open(a.image) as source:
        original = source.convert('RGB')
    size = checkpoint['image_size']
    image = to_tensor(original.resize((size, size), Image.Resampling.BILINEAR)).unsqueeze(0).to(device)
    with torch.no_grad():
        mask = (model(image)[0, 0].sigmoid().cpu().numpy() >= 0.5).astype(np.uint8)*255
    result = Image.fromarray(mask).resize(original.size, Image.Resampling.NEAREST)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    result.save(a.output)
    print(a.output)


if __name__ == '__main__':
    main()
