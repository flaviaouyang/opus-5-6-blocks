"""Linear warmup followed by cosine decay. No dependencies.

Plain training loop (any framework):

    for step in range(total_steps):
        lr = warmup_cosine_lr(step, total_steps, max_lr=3e-4, warmup_steps=500)
        for group in optimizer.param_groups:
            group["lr"] = lr
        ...

PyTorch LambdaLR (max_lr=1.0 makes this a multiplier on the optimizer's lr):

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: warmup_cosine_lr(s, total_steps, max_lr=1.0,
                                   warmup_steps=500, min_lr=0.1),
    )
"""

import math


def warmup_cosine_lr(
    step: int,
    total_steps: int,
    max_lr: float,
    warmup_steps: int = 0,
    min_lr: float = 0.0,
) -> float:
    """Return the learning rate for a 0-indexed optimizer step.

    Warmup rises linearly to max_lr, starting at max_lr / warmup_steps so the
    first step is not wasted at zero. Cosine decay then reaches min_lr on the
    last step (total_steps - 1), and the rate stays there afterwards.
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if not 0 <= warmup_steps < total_steps:
        raise ValueError(
            f"need 0 <= warmup_steps < total_steps, got {warmup_steps} and {total_steps}"
        )
    if not 0 <= min_lr <= max_lr:
        raise ValueError(f"need 0 <= min_lr <= max_lr, got {min_lr} and {max_lr}")

    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr

    decay_steps = max(1, total_steps - 1 - warmup_steps)
    progress = (step - warmup_steps) / decay_steps
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
