"""Linear ramp followed by a cosine taper, for a motor soft-start drive current."""

import math


def schedule(step: int, warmup: int, total: int, peak: float, floor: float) -> float:
    """Return the drive current at ``step``.

    - ``step < warmup``: linear ramp from 0 towards ``peak``
    - ``warmup <= step < total``: half-cosine taper from ``peak`` towards ``floor``
    - ``step >= total``: ``floor``

    Requires ``0 <= warmup < total`` and ``step >= 0``; inputs are not validated.
    """
    if step >= total:
        return float(floor)
    if step < warmup:
        return peak * step / warmup
    progress = math.pi * (step - warmup) / (total - warmup)
    return floor + (peak - floor) * 0.5 * (1 + math.cos(progress))
