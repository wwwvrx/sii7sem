"""Генерация из сохранённой LSTM без повторного обучения."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.runtime import get_device
from model import CharLSTM


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', default='lab3/results/best_model.pth')
    p.add_argument('--prompt', default='ROMEO:')
    p.add_argument('--length', type=int, default=500)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    p.add_argument('--output', help='Сохранить текст в UTF-8 файл')
    a = p.parse_args()
    device = get_device(a.device)
    checkpoint = torch.load(a.checkpoint, map_location=device, weights_only=True)
    model = CharLSTM(**checkpoint['model_config']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    text = model.generate(a.prompt, checkpoint['stoi'], a.length, a.temperature,
                          device, torch.Generator().manual_seed(a.seed))
    print(text)
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(text, encoding='utf-8')


if __name__ == '__main__':
    main()
