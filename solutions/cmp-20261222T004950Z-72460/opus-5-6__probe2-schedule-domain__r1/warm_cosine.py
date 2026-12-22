"""Linear-warmup + cosine-decay learning-rate schedule (stdlib only)."""

import math

__all__ = ["schedule"]


def schedule(step: int, warmup: int, total: int, peak: float, floor: float) -> float:
    """Return the learning rate at ``step``.

    - ``step < warmup``:          linear ramp ``peak * step / warmup``
    - ``warmup <= step < total``: cosine decay from ``peak`` to ``floor``
    - ``step >= total``:          ``floor``

    Requires integers with ``0 <= warmup < total``.
    """
    if not (0 <= warmup < total):
        raise ValueError(f"require 0 <= warmup < total, got warmup={warmup}, total={total}")
    if step < warmup:
        return peak * step / warmup
    if step < total:
        progress = (step - warmup) / (total - warmup)
        return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(floor)
