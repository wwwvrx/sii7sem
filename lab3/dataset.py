import urllib.request
from pathlib import Path

import torch
from torch.utils.data import Dataset

TEXT_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'


def prepare_text(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.download')
        urllib.request.urlretrieve(TEXT_URL, temporary)
        temporary.replace(path)
    text = path.read_text(encoding='utf-8')
    if not text.strip():
        raise ValueError('Текстовый датасет пуст')
    return text


class TextWindows(Dataset):
    def __init__(self, text, stoi, seq_length=100):
        self.tokens = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
        self.seq_length = seq_length
        if len(self.tokens) < seq_length + 1:
            raise ValueError(f'В каждой части текста нужно минимум {seq_length+1} символов')

    def __len__(self):
        return (len(self.tokens)-1) // self.seq_length

    def __getitem__(self, index):
        start = index*self.seq_length
        return (self.tokens[start:start+self.seq_length],
                self.tokens[start+1:start+self.seq_length+1])


def split_text(text, seq_length=100):
    train_end, val_end = int(len(text)*0.8), int(len(text)*0.9)
    # словарь строится по train, чтобы validation и test не влияли на набор символов модели.
    stoi = {ch: i for i, ch in enumerate(sorted(set(text[:train_end])))}
    unknown = set(text[train_end:]) - set(stoi)
    if unknown:
        raise ValueError(f'В val/test есть отсутствующие в train символы: {sorted(unknown)}')
    parts = [text[:train_end], text[train_end:val_end], text[val_end:]]
    return [TextWindows(part, stoi, seq_length) for part in parts], stoi
