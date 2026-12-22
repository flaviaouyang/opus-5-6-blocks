"""A single-device PyTorch training loop.

Run `python train.py` for a demo on synthetic data. To use it for real, replace
`build_model`, `build_loaders` and, if you aren't doing classification, `compute_loss`.
"""

import argparse
import math
import os
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split


@dataclass
class Config:
    epochs: int = 10
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_frac: float = 0.05  # fraction of all optimizer steps spent warming up
    grad_accum: int = 1  # effective batch size = batch_size * grad_accum
    clip_norm: float = 1.0
    log_every: int = 20  # in optimizer steps
    seed: int = 0
    out_dir: str = "checkpoints"
    resume: str = ""  # path to a checkpoint, e.g. checkpoints/last.pt


# --- Replace these for your task ---------------------------------------------


def build_model() -> nn.Module:
    return nn.Sequential(
        nn.Linear(20, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 3)
    )


def build_loaders(cfg: Config) -> tuple[DataLoader, DataLoader]:
    g = torch.Generator().manual_seed(cfg.seed)
    x = torch.randn(5000, 20, generator=g)
    y = (x @ torch.randn(20, 3, generator=g)).argmax(dim=1)
    train_set, val_set = random_split(TensorDataset(x, y), [4000, 1000], generator=g)
    pin = torch.cuda.is_available()
    return (
        DataLoader(train_set, cfg.batch_size, shuffle=True, pin_memory=pin),
        DataLoader(val_set, cfg.batch_size, pin_memory=pin),
    )


def compute_loss(model: nn.Module, batch) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (mean loss over the batch, number of correct predictions)."""
    x, y = batch
    logits = model(x)
    return F.cross_entropy(logits, y), (logits.argmax(dim=1) == y).sum()


# --- Training machinery ------------------------------------------------------


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device):
    # bf16 needs no gradient scaler; fall back to full precision without it.
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def to_device(batch, device: torch.device):
    return [t.to(device, non_blocking=True) for t in batch]


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    # Decay weight matrices only, not biases or normalization parameters.
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": cfg.weight_decay},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr)


def build_scheduler(optimizer, total_steps: int, warmup_frac: float):
    """Linear warmup, then cosine decay to zero."""
    warmup = max(1, int(total_steps * warmup_frac))

    def scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def save_checkpoint(path: Path, **state) -> None:
    # Write then rename, so an interrupted save can't corrupt the old checkpoint.
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device) -> tuple[float, float]:
    model.eval()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    n = 0
    for batch in loader:
        batch = to_device(batch, device)
        with autocast(device):
            loss, batch_correct = compute_loss(model, batch)
        size = len(batch[0])
        loss_sum += loss * size  # weight by size: the last batch may be smaller
        correct += batch_correct
        n += size
    return loss_sum.item() / n, correct.item() / n


def train(cfg: Config) -> None:
    torch.manual_seed(cfg.seed)
    device = pick_device()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_loaders(cfg)
    model = build_model().to(device)
    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum)
    scheduler = build_scheduler(optimizer, steps_per_epoch * cfg.epochs, cfg.warmup_frac)

    start_epoch, step, best_val = 0, 0, float("inf")
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, step, best_val = ckpt["epoch"] + 1, ckpt["step"], ckpt["best_val"]
        print(f"resumed from {cfg.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, cfg.epochs):
        # Reseeding per epoch makes a resumed run shuffle like an uninterrupted one.
        torch.manual_seed(cfg.seed + epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = torch.zeros((), device=device)  # summed on-device to avoid syncing
        running_steps = 0

        for i, batch in enumerate(train_loader):
            batch = to_device(batch, device)
            # The epoch's last accumulation group may hold fewer batches.
            group_start = i - i % cfg.grad_accum
            group_size = min(cfg.grad_accum, len(train_loader) - group_start)

            with autocast(device):
                loss, _ = compute_loss(model, batch)
            (loss / group_size).backward()
            running += loss.detach() / group_size

            if i + 1 < group_start + group_size:
                continue

            # Raises on NaN/inf gradients instead of silently wrecking the weights.
            grad_norm = nn.utils.clip_grad_norm_(
                model.parameters(), cfg.clip_norm, error_if_nonfinite=True
            )
            lr = scheduler.get_last_lr()[0]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            running_steps += 1

            if step % cfg.log_every == 0:
                print(
                    f"epoch {epoch} step {step} loss {running.item() / running_steps:.4f} "
                    f"lr {lr:.2e} grad_norm {grad_norm.item():.2f}"
                )
                running.zero_()
                running_steps = 0

        val_loss, val_acc = evaluate(model, val_loader, device)
        improved = val_loss < best_val
        best_val = min(best_val, val_loss)
        print(
            f"epoch {epoch} val_loss {val_loss:.4f} val_acc {val_acc:.3f}"
            + (" (best)" if improved else "")
        )

        state = dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            epoch=epoch,
            step=step,
            best_val=best_val,
            config=asdict(cfg),
        )
        save_checkpoint(out_dir / "last.pt", **state)
        if improved:
            save_checkpoint(out_dir / "best.pt", **state)


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__)
    for f in fields(Config):
        parser.add_argument(
            f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default
        )
    return Config(**vars(parser.parse_args()))


if __name__ == "__main__":
    train(parse_args())
