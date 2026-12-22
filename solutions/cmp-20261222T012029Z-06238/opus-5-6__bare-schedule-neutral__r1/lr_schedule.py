"""Learning-rate schedule: linear warmup, then cosine decay to a floor."""

import math


def warmup_cosine(
    step: int,
    *,
    max_lr: float,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr: float = 0.0,
) -> float:
    """Return the learning rate for a 0-indexed optimizer step.

    Rises linearly to `max_lr` at step `warmup_steps`, then follows a half
    cosine down to `min_lr` at step `total_steps - 1`, and stays there.
    The first step is never zero, so no update is wasted.
    """
    if not 0 <= warmup_steps < total_steps:
        raise ValueError("need 0 <= warmup_steps < total_steps")
    if not 0 <= min_lr <= max_lr:
        raise ValueError("need 0 <= min_lr <= max_lr")
    if step < 0:
        raise ValueError("step must be >= 0")

    if step < warmup_steps:
        return max_lr * (step + 1) / (warmup_steps + 1)

    decay_steps = max(1, total_steps - 1 - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / decay_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
