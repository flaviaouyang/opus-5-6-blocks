"""A decoder-only (GPT-style) transformer in PyTorch.

Pre-norm blocks, causal multi-head self-attention, rotary position embeddings,
GELU feed-forward layers, and a KV cache for generation.

Train a character-level language model on any text file:

    python transformer.py input.txt --steps 1000
"""

import argparse
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int
    max_len: int = 256  # longest sequence the model can attend over
    dim: int = 256
    n_layers: int = 4
    n_heads: int = 4
    mlp_ratio: int = 4
    dropout: float = 0.1

    def __post_init__(self):
        if self.dim % self.n_heads:
            raise ValueError("dim must be divisible by n_heads")
        if (self.dim // self.n_heads) % 2:
            raise ValueError("head size (dim / n_heads) must be even for rotary embeddings")


def rotary_table(head_dim, max_len, base=10000.0):
    """cos/sin of position * frequency, each of shape (max_len, head_dim / 2)."""
    freqs = base ** (-torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(max_len).float(), freqs)
    return angles.cos(), angles.sin()


def apply_rotary(x, cos, sin):
    """Rotate each pair of features by a position-dependent angle. x: (B, H, T, D)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.out = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        # (B, T, 3C) -> three tensors of shape (B, heads, T, head_dim)
        q, k, v = (
            self.qkv(x).view(B, T, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        )
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)

        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)

        # Scaled dot-product attention. Query i sits at absolute position S - T + i,
        # so it may see keys up to and including that position.
        S = k.size(2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        future = torch.ones(T, S, dtype=torch.bool, device=x.device).triu(S - T + 1)
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)

        y = self.dropout(weights) @ v
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.dropout(self.out(y)), (k, v)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.dim)
        self.attn = Attention(cfg)
        self.norm2 = nn.LayerNorm(cfg.dim)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.dim, cfg.mlp_ratio * cfg.dim),
            nn.GELU(),
            nn.Linear(cfg.mlp_ratio * cfg.dim, cfg.dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x, cos, sin, cache=None):
        a, cache = self.attn(self.norm1(x), cos, sin, cache)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x, cache


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight  # tie input and output embeddings

        cos, sin = rotary_table(cfg.dim // cfg.n_heads, cfg.max_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init)
        # Shrink layers that write to the residual stream, so its variance
        # doesn't grow with depth.
        for block in self.blocks:
            for layer in (block.attn.out, block.mlp[2]):
                nn.init.normal_(layer.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, tokens, caches=None):
        """tokens: (B, T) ints -> logits (B, T, vocab_size), and per-layer KV caches."""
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

    @torch.no_grad()
    def generate(self, tokens, n_new, temperature=1.0, top_k=None):
        """Append n_new sampled tokens to tokens (B, T). temperature=0 is greedy."""
        was_training = self.training
        self.eval()
        caches, step = None, tokens[:, -self.cfg.max_len :]
        for _ in range(n_new):
            if caches and caches[0][0].size(2) >= self.cfg.max_len:
                # Context is full: restart from the most recent half.
                caches, step = None, tokens[:, -max(1, self.cfg.max_len // 2) :]
            logits, caches = self(step, caches)
            logits = logits[:, -1]
            if temperature == 0:
                step = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                step = torch.multinomial(logits.softmax(dim=-1), 1)
            tokens = torch.cat([tokens, step], dim=1)
        self.train(was_training)
        return tokens


def get_batch(data, batch_size, length, device):
    """Random windows from data; the targets are the inputs shifted by one."""
    starts = torch.randint(len(data) - length, (batch_size,)).tolist()
    windows = torch.stack([data[s : s + length + 1] for s in starts]).to(device)
    return windows[:, :-1], windows[:, 1:]


def loss_fn(model, x, y):
    logits, _ = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten())


@torch.no_grad()
def evaluate(model, data, args, device, batches=10):
    model.eval()
    losses = [
        loss_fn(model, *get_batch(data, args.batch_size, args.max_len, device)).item()
        for _ in range(batches)
    ]
    model.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser(description="Train a character-level transformer.")
    p.add_argument("text", help="path to a UTF-8 text file")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--sample", type=int, default=300, help="characters to generate at the end")
    p.add_argument("--save", help="write a checkpoint to this path")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    with open(args.text, encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    index = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([index[c] for c in text])
    split = int(0.9 * len(data))
    train, val = data[:split], data[split:]
    if len(val) <= args.max_len:
        p.error(f"text is too short: need more than {10 * args.max_len} characters")

    cfg = Config(len(chars), args.max_len, args.dim, args.layers, args.heads)
    model = Transformer(cfg).to(device)
    print(f"{sum(q.numel() for q in model.parameters()):,} parameters on {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    warmup = max(1, min(100, args.steps // 10))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / args.steps))),
    )

    for step in range(1, args.steps + 1):
        loss = loss_fn(model, *get_batch(train, args.batch_size, args.max_len, device))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        if step % 100 == 0 or step == args.steps:
            val_loss = evaluate(model, val, args, device)
            print(f"step {step:5d}  train {loss.item():.3f}  val {val_loss:.3f}")

    if args.save:
        torch.save({"config": vars(cfg), "chars": chars, "model": model.state_dict()}, args.save)

    out = model.generate(data[None, :1].to(device), args.sample, temperature=0.8, top_k=20)
    print("\n" + "".join(chars[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
