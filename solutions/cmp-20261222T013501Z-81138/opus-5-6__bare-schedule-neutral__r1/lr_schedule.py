"""Linear warmup followed by cosine decay to a floor."""

import math


def warmup_cosine(step, *, total_steps, warmup_steps=0, min_ratio=0.1):
    """Return the learning-rate multiplier for a 0-indexed optimizer step.

    Rises linearly to 1.0 over `warmup_steps`, then follows a half cosine down
    to `min_ratio`, reached on the last step (`total_steps - 1`) and held after.
    The first warmup step is 1/warmup_steps, not 0, so no update is wasted.

    Plain Python:
        lr = peak_lr * warmup_cosine(step, total_steps=10_000, warmup_steps=500)

    PyTorch (set the optimizer's lr to the peak; call scheduler.step() once
    after each optimizer.step()):
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda s: warmup_cosine(s, total_steps=10_000, warmup_steps=500),
        )
    """
    if not 0 <= warmup_steps < total_steps:
        raise ValueError("need 0 <= warmup_steps < total_steps")
    if not 0.0 <= min_ratio <= 1.0:
        raise ValueError("min_ratio must be in [0, 1]")
    if step < 0:
        raise ValueError("step must be >= 0")

    if step < warmup_steps:
        return (step + 1) / warmup_steps

    decay_steps = max(1, total_steps - 1 - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / decay_steps)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
