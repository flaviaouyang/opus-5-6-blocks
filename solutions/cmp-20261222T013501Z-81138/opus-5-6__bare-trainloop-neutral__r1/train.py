"""A PyTorch training loop.

Run the built-in toy example:   python train.py
Continue an interrupted run:    python train.py --resume

To use it on your own problem, replace build_model, build_loaders and loss_fn.
"""

import argparse
import contextlib
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class Config:
    epochs: int = 10
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_frac: float = 0.05  # fraction of all steps spent warming up the LR
    min_lr_frac: float = 0.1  # final LR, as a fraction of lr
    grad_accum: int = 1  # micro-batches per optimizer step
    clip_norm: float = 1.0
    log_every: int = 20  # optimizer steps
    seed: int = 0
    out_dir: str = "checkpoints"
    resume: bool = False


# --- Replace these three for your problem -----------------------------------


def build_model() -> nn.Module:
    return nn.Sequential(nn.Linear(20, 128), nn.ReLU(), nn.Linear(128, 3))


def build_loaders(cfg: Config) -> tuple[DataLoader, DataLoader]:
    """Toy 3-class problem; labels come from a fixed random linear map."""
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(5000, 20, generator=g)
    y = (x @ torch.randn(20, 3, generator=g)).argmax(dim=1)
    train_ds = TensorDataset(x[:4000], y[:4000])
    val_ds = TensorDataset(x[4000:], y[4000:])
    pin = torch.cuda.is_available()
    return (
        DataLoader(train_ds, cfg.batch_size, shuffle=True, drop_last=True, pin_memory=pin),
        DataLoader(val_ds, cfg.batch_size, pin_memory=pin),
    )


def loss_fn(model: nn.Module, batch) -> torch.Tensor:
    """Return the mean loss over the batch."""
    x, y = batch
    return F.cross_entropy(model(x), y)


# --- Training ---------------------------------------------------------------


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device):
    """bfloat16 on GPUs that support it, full precision everywhere else."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def to_device(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return [to_device(v, device) for v in batch]
    return batch


def batch_len(batch) -> int:
    while not isinstance(batch, torch.Tensor):
        batch = next(iter(batch.values() if isinstance(batch, dict) else batch))
    return batch.shape[0]


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    # Weight decay applies to weight matrices only, not biases or norm layers.
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": cfg.weight_decay},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr)


def build_scheduler(optimizer, total_steps: int, cfg: Config):
    """Linear warmup, then cosine decay to min_lr_frac * lr."""
    warmup = int(cfg.warmup_frac * total_steps)

    def scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = to_device(batch, device)
        with autocast(device):
            loss = loss_fn(model, batch)
        n = batch_len(batch)  # weight by size, since the last batch may be smaller
        total += loss.item() * n
        count += n
    return total / count


def save_checkpoint(path: Path, state: dict) -> None:
    # Write then rename, so a crash mid-save can't corrupt the existing file.
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def train(cfg: Config) -> nn.Module:
    torch.manual_seed(cfg.seed)
    device = pick_device()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_loaders(cfg)
    model = build_model().to(device)
    optimizer = build_optimizer(model, cfg)
    n_batches = len(train_loader)
    if n_batches == 0:
        raise ValueError("Training loader is empty: is batch_size larger than the dataset?")
    steps_per_epoch = math.ceil(n_batches / cfg.grad_accum)
    scheduler = build_scheduler(optimizer, steps_per_epoch * cfg.epochs, cfg)

    start_epoch, step, best_val = 0, 0, float("inf")
    if cfg.resume:
        ckpt = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, step, best_val = ckpt["epoch"] + 1, ckpt["step"], ckpt["best_val"]
        torch.set_rng_state(ckpt["rng"])
        if device.type == "cuda" and ckpt["cuda_rng"]:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        print(f"resumed after epoch {start_epoch}, step {step}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={n_params:,} steps/epoch={steps_per_epoch}")

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t0 = time.perf_counter()
        running = torch.zeros((), device=device)  # kept on device to avoid a sync per batch
        running_n = 0

        for i, batch in enumerate(train_loader):
            batch = to_device(batch, device)
            with autocast(device):
                loss = loss_fn(model, batch)

            # The epoch's last accumulation group may be short, so divide by its real size.
            group_start = i - i % cfg.grad_accum
            group_size = min(cfg.grad_accum, n_batches - group_start)
            (loss / group_size).backward()
            running += loss.detach()
            running_n += 1

            if i + 1 < group_start + group_size:
                continue

            # Raises on NaN/inf gradients rather than silently wrecking the weights.
            grad_norm = nn.utils.clip_grad_norm_(
                model.parameters(), cfg.clip_norm, error_if_nonfinite=True
            )
            lr = scheduler.get_last_lr()[0]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % cfg.log_every == 0:
                print(
                    f"epoch {epoch + 1} step {step} loss {running.item() / running_n:.4f} "
                    f"lr {lr:.2e} grad_norm {grad_norm.item():.2f}"
                )
                running.zero_()
                running_n = 0

        val_loss = evaluate(model, val_loader, device)
        is_best = val_loss < best_val
        best_val = min(best_val, val_loss)
        print(
            f"== epoch {epoch + 1}/{cfg.epochs} val_loss {val_loss:.4f} "
            f"({time.perf_counter() - t0:.1f}s){' *best' if is_best else ''}"
        )

        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "step": step,
            "best_val": best_val,
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        save_checkpoint(out_dir / "last.pt", state)
        if is_best:
            save_checkpoint(out_dir / "best.pt", state)

    return model


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    for name, default in vars(Config()).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(flag, action="store_true", help="continue from last.pt")
        else:
            parser.add_argument(flag, type=type(default), default=default, help="default: %(default)s")
    return Config(**vars(parser.parse_args()))


if __name__ == "__main__":
    train(parse_args())
