"""Character tokenizer and batch sampling."""

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


class CharTokenizer:
    def __init__(self, chars):
        self.chars = "".join(chars)
        self.index = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    def __len__(self):
        return len(self.chars)

    def encode(self, text):
        return [self.index[c] for c in text]

    def decode(self, ids):
        return "".join(self.chars[int(i)] for i in ids)

    def tensor(self, text):
        return torch.tensor(self.encode(text), dtype=torch.long)


def load_corpus():
    train = (ROOT / "data" / "train.txt").read_text(encoding="ascii")
    val = (ROOT / "data" / "val.txt").read_text(encoding="ascii")
    tok = CharTokenizer.from_text(train)
    return tok, tok.tensor(train), tok.tensor(val)


def get_batch(data, batch_size, context, generator=None):
    starts = torch.randint(len(data) - context - 1, (batch_size,), generator=generator)
    idx = starts[:, None] + torch.arange(context + 1)
    chunk = data[idx]
    return chunk[:, :-1], chunk[:, 1:]
