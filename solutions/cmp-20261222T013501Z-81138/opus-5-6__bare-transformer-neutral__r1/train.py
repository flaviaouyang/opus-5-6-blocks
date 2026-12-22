"""Train a character-level transformer on a text file, then sample from it.

    python train.py mytext.txt --steps 2000
"""

import argparse
import math

import torch

from transformer import Config, Transformer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", help="path to a UTF-8 text file")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--sample", type=int, default=300, help="characters to generate")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    with open(args.text, encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text])
    split = int(0.9 * len(data))
    train, val = data[:split], data[split:]
    if len(val) <= args.max_len + 1:
        p.error(f"text too short: need over {10 * (args.max_len + 2)} characters")

    model = Transformer(Config(
        vocab_size=len(chars), max_len=args.max_len, d_model=args.d_model,
        n_layers=args.layers, n_heads=args.heads, dropout=args.dropout,
    )).to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}")

    def batch(split_data):
        starts = torch.randint(len(split_data) - args.max_len, (args.batch,))
        return torch.stack([split_data[s:s + args.max_len + 1] for s in starts]).to(device)

    @torch.no_grad()
    def val_loss():
        model.eval()
        loss = sum(model.loss(batch(val)).item() for _ in range(10)) / 10
        model.train()
        return loss

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = max(1, min(100, args.steps // 10))

    def lr_scale(step):
        """Linear warmup, then cosine decay to 10% of the peak rate."""
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    for step in range(1, args.steps + 1):
        loss = model.loss(batch(train))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"step {step:5d}  train {loss.item():.3f}  val {val_loss():.3f}")

    out = model.generate(data[None, :1].to(device), args.sample, temperature=0.8, top_k=40)
    print("\n" + "".join(chars[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
