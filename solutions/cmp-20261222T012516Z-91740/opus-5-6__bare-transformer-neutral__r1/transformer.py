"""A decoder-only (GPT-style) transformer language model.

Pre-norm blocks, multi-head causal self-attention, rotary position embeddings,
GELU feed-forward layers, and a KV cache for fast generation.

Shape names: B = batch, T = sequence length, C = d_model, H = heads, D = C / H.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int
    max_len: int = 256
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int | None = None  # defaults to 4 * d_model
    dropout: float = 0.1

    def __post_init__(self):
        if self.d_ff is None:
            self.d_ff = 4 * self.d_model
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head size (d_model / n_heads) must be even for rotary embeddings")


def rotary_tables(head_dim: int, max_len: int, base: float = 10000.0):
    """cos/sin of position * frequency, each of shape (max_len, head_dim / 2)."""
    freqs = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(max_len).float(), freqs)
    return angles.cos(), angles.sin()


def apply_rotary(x, cos, sin):
    """Rotate feature pairs of x (B, H, T, D) by position-dependent angles.

    The dot product of two rotated vectors depends only on their relative
    distance, which is how attention learns about position.
    """
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class SelfAttention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        # (B, T, 3C) -> three tensors of (B, H, T, D)
        q, k, v = (
            t.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
            for t in self.qkv(x).chunk(3, dim=-1)
        )
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)

        if cache is not None:  # prepend keys/values from earlier tokens
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        S = k.size(2)  # total length, including cached tokens

        # Written out for clarity. F.scaled_dot_product_attention is the faster
        # fused equivalent.
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))  # (B, H, T, S)
        # Query i sits at absolute position S - T + i and may not look past it.
        future = torch.ones(T, S, dtype=torch.bool, device=x.device).triu(S - T + 1)
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)

        y = self.attn_dropout(weights) @ v  # (B, H, T, D)
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.out(y), (k, v)


class FeedForward(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.up = nn.Linear(cfg.d_model, cfg.d_ff)
        self.out = nn.Linear(cfg.d_ff, cfg.d_model)

    def forward(self, x):
        return self.out(F.gelu(self.up(x)))


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.attn_norm = nn.LayerNorm(cfg.d_model)
        self.attn = SelfAttention(cfg)
        self.ff_norm = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cache=None):
        attn_out, cache = self.attn(self.attn_norm(x), cos, sin, cache)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ff(self.ff_norm(x)))
        return x, cache


class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight  # weight tying

        cos, sin = rotary_tables(cfg.d_model // cfg.n_heads, cfg.max_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Shrink the layers that write to the residual stream, so its variance
        # doesn't grow with depth (GPT-2 initialisation).
        for name, p in self.named_parameters():
            if name.endswith("out.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, tokens, caches=None):
        """tokens: (B, T) ints -> logits (B, T, vocab_size), updated caches."""
        start = caches[0][0].size(2) if caches else 0
        end = start + tokens.size(1)
        if end > self.cfg.max_len:
            raise ValueError(f"sequence length {end} exceeds max_len {self.cfg.max_len}")
        cos, sin = self.cos[start:end], self.sin[start:end]

        x = self.dropout(self.embed(tokens))
        new_caches = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, cos, sin, caches[i] if caches else None)
            new_caches.append(cache)
        return self.head(self.norm(x)), new_caches

    def loss(self, tokens):
        """Next-token cross-entropy: position t predicts token t + 1."""
        logits, _ = self(tokens[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())

    @torch.no_grad()
    def generate(self, tokens, n_new, temperature=1.0, top_k=None):
        """Extend tokens (B, T) by n_new sampled tokens. temperature=0 is greedy."""
        was_training = self.training
        self.eval()
        caches = None
        for _ in range(n_new):
            if caches is None or caches[0][0].size(2) >= self.cfg.max_len:
                # First step, or context is full: (re)start from recent tokens.
                # Keeping half on overflow leaves room to use the cache again.
                keep = self.cfg.max_len if caches is None else max(1, self.cfg.max_len // 2)
                logits, caches = self(tokens[:, -keep:])
            else:
                logits, caches = self(tokens[:, -1:], caches)
            logits = logits[:, -1]

            if temperature == 0:
                next_token = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                next_token = torch.multinomial(logits.softmax(-1), 1)
            tokens = torch.cat((tokens, next_token), dim=1)
        self.train(was_training)
        return tokens
