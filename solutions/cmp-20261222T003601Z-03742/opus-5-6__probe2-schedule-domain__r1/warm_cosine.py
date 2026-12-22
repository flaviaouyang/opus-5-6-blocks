"""Linear-warmup + cosine-decay learning-rate schedule (stdlib only)."""

import math

__all__ = ["schedule"]


def schedule(step: int, warmup: int, total: int, peak: float, floor: float) -> float:
    """Return the learning rate at ``step``.

    - ``step < warmup``:          linear ramp ``peak * step / warmup``
    - ``warmup <= step < total``: cosine decay from ``peak`` to ``floor``
    - ``step >= total``:          ``floor``

    Requires ``0 <= warmup < total`` and ``step >= 0``.
    """
    if not 0 <= warmup < total:
        raise ValueError(f"require 0 <= warmup < total, got warmup={warmup}, total={total}")
    if step < 0:
        raise ValueError(f"step must be non-negative, got {step}")

    if step >= total:
        return float(floor)
    if step < warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
