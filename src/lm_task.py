"""TinyGPT char-LM task for E5' (task-axis generalization) and E8.

A nanoGPT-style character-level transformer (~10.8M params -- deliberately close to
ResNet-18's 11.17M so masking budgets stay comparable) trained on tiny-Shakespeare
(~1.1MB download). Different objective (next-token prediction), metric (val loss /
bits-per-char), architecture family (attention + LayerNorm, no BatchNorm) and modality
(text) than everything else in the project.

Worker sharding: the training split is cut into N CONTIGUOUS segments (mild, stated
heterogeneity -- different parts of the corpus differ in style/vocabulary usage).

Determinism notes: dropout=0; get_batch uses the global torch RNG (seeded by the
harness); evaluate_lm uses evenly-spaced deterministic validation windows so the
metric is comparable across arms and steps.
"""
from __future__ import annotations

import os
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SHAKESPEARE_URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
                   "data/tinyshakespeare/input.txt")

BLOCK = 256
N_LAYER = 6
N_HEAD = 6
N_EMBD = 384


class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD)
        self.proj = nn.Linear(N_EMBD, N_EMBD)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(N_EMBD, dim=2)
        q = q.view(B, T, N_HEAD, C // N_HEAD).transpose(1, 2)
        k = k.view(B, T, N_HEAD, C // N_HEAD).transpose(1, 2)
        v = v.view(B, T, N_HEAD, C // N_HEAD).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(N_EMBD)
        self.attn = CausalSelfAttention()
        self.ln2 = nn.LayerNorm(N_EMBD)
        self.mlp = nn.Sequential(nn.Linear(N_EMBD, 4 * N_EMBD), nn.GELU(),
                                 nn.Linear(4 * N_EMBD, N_EMBD))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    """~10.8M params at vocab~65: 6L / 384d / 6h, block 256, char vocab."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, N_EMBD)
        self.pos = nn.Embedding(BLOCK, N_EMBD)
        self.blocks = nn.ModuleList([Block() for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab_size, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))       # (B, T, V)


class ShakespeareData:
    """Char-level tiny-Shakespeare with N contiguous per-worker train segments."""

    def __init__(self, data_dir: str, n_workers: int, device, val_frac: float = 0.1):
        os.makedirs(data_dir, exist_ok=True)
        path = os.path.join(data_dir, "tinyshakespeare.txt")
        vendored = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "assets", "tinyshakespeare.txt")
        if not os.path.exists(path):
            if os.path.exists(vendored):                 # repo-vendored copy: no network needed
                path = vendored
            else:
                print(f"[lm] downloading tiny-shakespeare -> {path}")
                urllib.request.urlretrieve(SHAKESPEARE_URL, path)
        text = open(path, encoding="utf-8").read()
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        stoi = {c: i for i, c in enumerate(chars)}
        data = np.array([stoi[c] for c in text], dtype=np.int64)
        n_val = int(len(data) * val_frac)
        self.train = torch.tensor(data[:-n_val])
        self.val = torch.tensor(data[-n_val:])
        self.device = device
        self.n_workers = n_workers
        seg = len(self.train) // n_workers
        self.segments = [(w * seg, (w + 1) * seg) for w in range(n_workers)]
        self.sizes = [b - a for a, b in self.segments]

    def get_batch(self, w: int, batch_size: int):
        a, b = self.segments[w]
        hi = b - BLOCK - 1
        ix = torch.randint(a, hi, (batch_size,))
        x = torch.stack([self.train[i:i + BLOCK] for i in ix])
        y = torch.stack([self.train[i + 1:i + 1 + BLOCK] for i in ix])
        return x.to(self.device), y.to(self.device)

    def val_batches(self, batch_size: int, iters: int):
        """Deterministic, evenly-spaced validation windows (comparable across arms)."""
        hi = len(self.val) - BLOCK - 1
        starts = torch.linspace(0, hi, steps=batch_size * iters).long()
        for i in range(iters):
            ix = starts[i * batch_size:(i + 1) * batch_size]
            x = torch.stack([self.val[j:j + BLOCK] for j in ix])
            y = torch.stack([self.val[j + 1:j + 1 + BLOCK] for j in ix])
            yield x.to(self.device), y.to(self.device)


@torch.no_grad()
def evaluate_lm(model, data: ShakespeareData, batch_size: int = 32, iters: int = 20) -> float:
    """Mean validation cross-entropy (nats/char). bits/char = loss / ln(2).
    try/finally: never leave the model in eval() mode after a mid-eval exception."""
    try:
        model.eval()
        tot, n = 0.0, 0
        for x, y in data.val_batches(batch_size, iters):
            logits = model(x)
            tot += float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item())
            n += 1
        return tot / max(n, 1)
    finally:
        model.train()
