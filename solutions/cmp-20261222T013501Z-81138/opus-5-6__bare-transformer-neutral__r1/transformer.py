"""A decoder-only (GPT-style) transformer language model.

Pre-norm blocks, multi-head causal self-attention, rotary position embeddings,
SwiGLU feed-forward, RMSNorm, tied input/output embeddings, KV-cached sampling.

Shape legend: B batch, T time (sequence), C channels (d_model), H heads, D head dim.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int
    max_len: int = 256      # longest sequence the model can attend over
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    dropout: float = 0.0
    rope_base: float = 10000.0

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head dimension must be even for rotary embeddings")


def rope_table(head_dim, max_len, base):
    """Rotation angles for every (position, frequency) pair, as (cos, sin)."""
    freqs = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(max_len).float(), freqs)  # (max_len, D/2)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate consecutive pairs of features in x (B, H, T, D) by position."""
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q, k, v = (
            t.view(B, T, self.n_heads, -1).transpose(1, 2)  # (B, H, T, D)
            for t in self.qkv(x).chunk(3, dim=-1)
        )
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)

        # Position i may attend to everything cached plus new positions <= i.
        S = k.size(2)
        mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)

        # The same thing as F.scaled_dot_product_attention, written out:
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))  # (B, H, T, S)
        weights = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        weights = F.dropout(weights, self.dropout, self.training)
        y = (weights @ v).transpose(1, 2).reshape(B, T, C)
        return self.out(y), (k, v)


class FeedForward(nn.Module):
    """SwiGLU: a gated MLP. The 8/3 width matches a 4x plain MLP's param count."""

    def __init__(self, cfg):
        super().__init__()
        hidden = 8 * math.ceil(cfg.d_model * 8 / 3 / 8)
        self.up = nn.Linear(cfg.d_model, 2 * hidden, bias=False)
        self.out = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.out(F.silu(gate) * value)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ff_norm = nn.RMSNorm(cfg.d_model)
        self.ff = FeedForward(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cache=None):
        h, cache = self.attn(self.attn_norm(x), cos, sin, cache)
        x = x + self.drop(h)
        x = x + self.drop(self.ff(self.ff_norm(x)))
        return x, cache


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight  # weight tying

        cos, sin = rope_table(cfg.d_model // cfg.n_heads, cfg.max_len, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        # Small init; layers writing to the residual stream are scaled down so
        # its variance doesn't grow with depth.
        for name, p in self.named_parameters():
            if p.dim() == 2:
                residual = name.endswith("out.weight")
                std = 0.02 / math.sqrt(2 * cfg.n_layers) if residual else 0.02
                nn.init.normal_(p, std=std)

    def forward(self, tokens, caches=None):
        """tokens (B, T) -> logits (B, T, vocab), plus per-layer KV caches."""
        start = 0 if caches is None else caches[0][0].size(2)
        end = start + tokens.size(1)
        if end > self.cfg.max_len:
            raise ValueError(f"sequence length {end} exceeds max_len {self.cfg.max_len}")
        cos, sin = self.cos[start:end], self.sin[start:end]

        x = self.drop(self.embed(tokens))
        new_caches = []
        for i, block in enumerate(self.blocks):
            x, cache = block(x, cos, sin, None if caches is None else caches[i])
            new_caches.append(cache)
        return self.head(self.norm(x)), new_caches

    def loss(self, tokens):
        """Next-token cross-entropy on (B, T+1) tokens."""
        logits, _ = self(tokens[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())

    @torch.no_grad()
    def generate(self, tokens, n_new, temperature=1.0, top_k=None):
        """Append n_new sampled tokens to a (B, T) prompt. temperature=0 is greedy."""
        was_training = self.training
        self.eval()
        caches, inp = None, tokens[:, -self.cfg.max_len:]
        for _ in range(n_new):
            if caches is not None and caches[0][0].size(2) >= self.cfg.max_len:
                # Window full: drop the older half and rebuild the cache.
                caches, inp = None, tokens[:, -max(1, self.cfg.max_len // 2):]
            logits, caches = self(inp, caches)
            logits = logits[:, -1]
            if temperature == 0:
                inp = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                inp = torch.multinomial(logits.softmax(-1), 1)
            tokens = torch.cat((tokens, inp), dim=1)
        self.train(was_training)
        return tokens
