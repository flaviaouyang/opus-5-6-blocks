"""A small, general-purpose PyTorch training loop.

Import `train` and pass your own model, loaders and loss, or run this file for a
demo on synthetic data:

    python train.py
    python train.py --epochs 20 --resume checkpoints/last.pt
"""

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split


@dataclass
class TrainConfig:
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 50
    grad_accum: int = 1  # batches per optimizer step
    max_grad_norm: float = 1.0
    log_every: int = 20  # in optimizer steps
    ckpt_dir: str = "checkpoints"
    resume: str | None = None


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_optimizer(model, cfg):
    """AdamW, with no weight decay on biases and normalization parameters."""
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim >= 2], "weight_decay": cfg.weight_decay},
            {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
        ],
        lr=cfg.lr,
    )


def make_scheduler(optimizer, warmup_steps, total_steps):
    """Linear warmup followed by cosine decay to zero."""

    def scale(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def save_checkpoint(path, **state):
    """Write to a temp file, then rename, so a crash can't corrupt a checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, autocast):
    """Mean per-example loss. Assumes loss_fn averages over the batch."""
    model.eval()
    total, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast():
            loss = loss_fn(model(x), y)
        total += loss.item() * len(x)
        count += len(x)
    return total / count


def train(model, train_loader, val_loader, loss_fn, cfg):
    """Train `model`, saving last.pt and best.pt to cfg.ckpt_dir. Returns best val loss.

    Loaders must yield (inputs, targets) and have a length.
    """
    device = pick_device()
    model.to(device)

    # Mixed precision where bf16 is supported (no loss scaling needed), else full precision.
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def autocast():
        return torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp)

    num_batches = len(train_loader)
    total_steps = math.ceil(num_batches / cfg.grad_accum) * cfg.epochs
    optimizer = make_optimizer(model, cfg)
    scheduler = make_scheduler(optimizer, cfg.warmup_steps, total_steps)

    start_epoch, step, best_val = 0, 0, float("inf")
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, step, best_val = ckpt["epoch"] + 1, ckpt["step"], ckpt["best_val"]
        print(f"resumed from {cfg.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), device=device)

        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            # The last accumulation window of an epoch may be shorter than grad_accum.
            window_start = i - i % cfg.grad_accum
            window = min(cfg.grad_accum, num_batches - window_start)

            with autocast():
                loss = loss_fn(model(x), y) / window
            loss.backward()
            step_loss += loss.detach()

            if i + 1 < window_start + window:
                continue

            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            lr = scheduler.get_last_lr()[0]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % cfg.log_every == 0:
                loss_value = step_loss.item()  # .item() syncs the GPU, so only do it here
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"loss is {loss_value} at step {step}")
                print(
                    f"epoch {epoch} step {step}/{total_steps} "
                    f"loss {loss_value:.4f} grad_norm {grad_norm.item():.2f} lr {lr:.2e}"
                )
            step_loss.zero_()

        val_loss = evaluate(model, val_loader, loss_fn, device, autocast)
        is_best = val_loss < best_val
        best_val = min(best_val, val_loss)
        print(f"epoch {epoch} val_loss {val_loss:.4f}{' (best)' if is_best else ''}")

        state = dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            epoch=epoch,
            step=step,
            best_val=best_val,
        )
        save_checkpoint(Path(cfg.ckpt_dir) / "last.pt", **state)
        if is_best:
            save_checkpoint(Path(cfg.ckpt_dir) / "best.pt", **state)

    return best_val


def main():
    parser = argparse.ArgumentParser(description="Demo: classify synthetic data.")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--grad-accum", type=int, default=TrainConfig.grad_accum)
    parser.add_argument("--ckpt-dir", default=TrainConfig.ckpt_dir)
    parser.add_argument("--resume")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    # ---- Replace from here with your own data, model and loss. ----
    x = torch.randn(5000, 20)
    y = (x[:, 0] * x[:, 1] > 0).long()  # not linearly separable
    train_set, val_set = random_split(TensorDataset(x, y), [4000, 1000])
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(val_set, args.batch_size, pin_memory=pin)

    model = nn.Sequential(nn.Linear(20, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2))
    loss_fn = nn.CrossEntropyLoss()
    # ---- To here. ----

    cfg = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        grad_accum=args.grad_accum,
        ckpt_dir=args.ckpt_dir,
        resume=args.resume,
    )
    best_val = train(model, train_loader, val_loader, loss_fn, cfg)
    print(f"done, best val_loss {best_val:.4f}")


if __name__ == "__main__":
    main()
