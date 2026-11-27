import torch
from torch import nn


class CharLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, hidden_size=128, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers,
                            batch_first=True, dropout=0.2 if num_layers > 1 else 0)
        self.output = nn.Linear(hidden_size, vocab_size)

    def forward(self, tokens, state=None):
        features, state = self.lstm(self.embedding(tokens), state)
        return self.output(features), state

    @torch.no_grad()
    def generate(self, prompt, stoi, length=500, temperature=0.8, device='cpu', generator=None):
        if not prompt or temperature <= 0 or length < 0:
            raise ValueError('Нужны непустой prompt, temperature > 0 и length >= 0')
        unknown = sorted(set(prompt) - set(stoi))
        if unknown:
            raise ValueError(f'Символы отсутствуют в словаре: {unknown}')
        self.eval()
        itos = {i: ch for ch, i in stoi.items()}
        tokens = torch.tensor([[stoi[ch] for ch in prompt]], device=device)
        logits, state = self(tokens)
        result = prompt
        for _ in range(length):
            # генератор случайных чисел работает на CPU независимо от устройства модели.
            probabilities = torch.softmax(logits[0, -1].float().cpu() / temperature, dim=-1)
            index = torch.multinomial(probabilities, 1, generator=generator).item()
            result += itos[index]
            logits, state = self(torch.tensor([[index]], device=device), state)
        return result
