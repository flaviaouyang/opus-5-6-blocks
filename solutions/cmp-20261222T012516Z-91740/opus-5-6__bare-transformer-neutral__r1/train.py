"""Train a character-level language model on a text file, then sample from it.

    python train.py mytext.txt
    python train.py mytext.txt --steps 5000 --d-model 384 --layers 6
"""

import argparse
import math
import time
from pathlib import Path

import torch

from transformer import Config, Transformer


def get_batch(data, batch_size, length, device):
    starts = torch.randint(len(data) - length, (batch_size,))
    # length + 1 tokens: inputs and targets overlap, shifted by one.
    return torch.stack([data[s : s + length + 1] for s in starts]).to(device)


@torch.no_grad()
def evaluate(model, data, batch_size, length, device, n_batches=20):
    model.eval()
    losses = [model.loss(get_batch(data, batch_size, length, device)).item() for _ in range(n_batches)]
    model.train()
    return sum(losses) / len(losses)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", type=Path)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--prompt", default="\n")
    p.add_argument("--out", type=Path, default=Path("model.pt"))
    args = p.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    text = args.text.read_text(encoding="utf-8")
    vocab = sorted(set(text))
    index = {ch: i for i, ch in enumerate(vocab)}
    data = torch.tensor([index[ch] for ch in text])
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    if len(val_data) <= args.max_len:
        p.error(f"text is too short: need more than {10 * args.max_len} characters for --max-len {args.max_len}")

    cfg = Config(
        vocab_size=len(vocab), max_len=args.max_len, d_model=args.d_model,
        n_heads=args.heads, n_layers=args.layers, dropout=args.dropout,
    )
    model = Transformer(cfg).to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{len(vocab)} characters in vocab, device {device}")

    # Weight decay on matrices only, not on biases and norms.
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ],
        lr=args.lr, betas=(0.9, 0.95),
    )
    # Linear warmup, then cosine decay to 10% of the peak learning rate.
    warmup = max(1, min(100, args.steps // 10))

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    start = time.time()
    for step in range(1, args.steps + 1):
        loss = model.loss(get_batch(train_data, args.batch_size, args.max_len, device))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % args.eval_every == 0 or step == args.steps:
            val = evaluate(model, val_data, args.batch_size, args.max_len, device)
            print(f"step {step:5d}  train {loss.item():.3f}  val {val:.3f}  {time.time() - start:.0f}s")

    torch.save({"config": vars(cfg), "vocab": vocab, "model": model.state_dict()}, args.out)
    print(f"saved {args.out}\n")

    prompt = [index[ch] for ch in args.prompt if ch in index] or [0]
    sample = model.generate(torch.tensor([prompt], device=device), 400, temperature=0.8, top_k=40)
    print("".join(vocab[i] for i in sample[0].tolist()))


if __name__ == "__main__":
    main()
