"""ЛР3: обучение LSTM, perplexity и генерация текста с разной температурой."""
import argparse
import hashlib
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.runtime import get_device, save_json, seed_everything
from dataset import prepare_text, split_text, TEXT_URL
from model import CharLSTM


def epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total_loss, total_tokens = 0., 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in tqdm(loader, desc='Train' if optimizer else 'Evaluate', leave=False):
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item()*y.numel()
            total_tokens += y.numel()
    return total_loss / total_tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--text_file', default='lab3/data/shakespeare.txt', help='UTF-8 корпус; при отсутствии скачивается Tiny Shakespeare')
    p.add_argument('--results_dir', default='lab3/results')
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--seq_length', type=int, default=100)
    p.add_argument('--hidden_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=0.002)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    p.add_argument('--quick', action='store_true', help='Первые 100000 символов')
    p.add_argument('--prompt', default='ROMEO:')
    p.add_argument('--length', type=int, default=500)
    a = p.parse_args()
    if min(a.epochs, a.batch_size, a.seq_length, a.hidden_size) < 1:
        p.error('Размеры и число эпох должны быть положительными')
    seed_everything(a.seed)
    text = prepare_text(a.text_file)
    if a.quick:
        text = text[:100000]
    datasets, stoi = split_text(text, a.seq_length)
    if not a.prompt or set(a.prompt)-set(stoi):
        p.error('Prompt должен быть непустым и состоять из символов обучающего корпуса')
    generator = torch.Generator().manual_seed(a.seed)
    loaders = [DataLoader(ds, batch_size=a.batch_size, shuffle=(i == 0), generator=generator)
               for i, ds in enumerate(datasets)]
    device = get_device(a.device)
    config = dict(vocab_size=len(stoi), embedding_dim=64, hidden_size=a.hidden_size, num_layers=2)
    model = CharLSTM(**config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    out = Path(a.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_loss, history = math.inf, {'train_loss': [], 'val_loss': []}
    print(f'ЛР3: {len(text)} символов, словарь {len(stoi)}, устройство {device}')
    for i in range(a.epochs):
        train_loss = epoch(model, loaders[0], device, optimizer)
        val_loss = epoch(model, loaders[1], device)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        print(f'Эпоха {i+1}: train loss={train_loss:.4f}, val loss={val_loss:.4f}, perplexity={math.exp(val_loss):.2f}')
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({'model_state_dict': model.state_dict(), 'model_config': config,
                        'stoi': stoi, 'epoch': i+1}, out / 'best_model.pth')
    checkpoint = torch.load(out / 'best_model.pth', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_loss = epoch(model, loaders[2], device)
    samples = []
    for temperature in (0.5, 0.8, 1.1):
        generated = model.generate(a.prompt, stoi, a.length, temperature, device,
                                   torch.Generator().manual_seed(a.seed))
        samples.append(f'Temperature={temperature}\n{generated}')
    (out / 'generated_samples.txt').write_text('\n\n' + '\n\n'.join(samples), encoding='utf-8')
    save_json(out / 'training_history.json', history)
    metrics = {'test_loss': test_loss, 'test_perplexity': math.exp(test_loss),
               'best_epoch': checkpoint['epoch'], 'vocab_size': len(stoi),
               'characters': len(text), 'windows': [len(ds) for ds in datasets]}
    save_json(out / 'evaluation_metrics.json', metrics)
    save_json(out / 'experiment_config.json', {**vars(a), 'source_url': TEXT_URL,
              'text_sha256': hashlib.sha256(text.encode()).hexdigest(), 'model': config})
    fig, ax = plt.subplots()
    for name, values in history.items():
        ax.plot(range(1, len(values)+1), values, label=name)
    ax.set(xlabel='Epoch', ylabel='Cross entropy', title='Text generation: train / validation')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'training_curves.png', dpi=160)
    plt.close(fig)
    (out / 'evaluation_report.txt').write_text(
        f'ЛР3: символьная LSTM\nДатасет: {a.text_file}\n'
        f'Test loss: {test_loss:.4f}\nTest perplexity: {math.exp(test_loss):.2f}\n'
        f'Лучшая эпоха: {checkpoint["epoch"]}\n'
        'Train/val/test — последовательные непересекающиеся части корпуса 80/10/10.\n'
        'Малая perplexity отражает предсказание символов, а не гарантирует связный смысл.\n', encoding='utf-8')
    print(metrics)


if __name__ == '__main__':
    main()
