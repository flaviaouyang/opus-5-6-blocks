"""Asymmetric (affine) quantization helpers for quantization-aware weight rounding.

Pure Python: depends only on the standard library ``math`` module.
"""

import math

__all__ = ["quantize", "dequantize"]


def _rnd(x):
    """Round half up: floor(x + 0.5), returned as an int."""
    return int(math.floor(x + 0.5))


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def quantize(values, bits):
    """Affine-quantize ``values`` to unsigned ``bits``-bit integers.

    Returns ``(q, scale, zero_point)`` where ``q`` is a list of ints in
    ``[0, 2**bits - 1]``. The represented range always includes 0.0.

    Raises ``ValueError`` if ``values`` is empty.
    """
    values = list(values)
    if not values:
        raise ValueError("values must be non-empty")

    lo = min(min(values), 0.0)
    hi = max(max(values), 0.0)
    qmax = 2 ** bits - 1
    scale = (hi - lo) / qmax if hi != lo else 1.0
    zero_point = _clamp(_rnd(-lo / scale), 0, qmax)
    q = [_clamp(_rnd(v / scale) + zero_point, 0, qmax) for v in values]
    return q, scale, zero_point


def dequantize(q, scale, zero_point):
    """Map quantized ints back to floats: ``scale * (q[i] - zero_point)``."""
    return [scale * (qi - zero_point) for qi in q]
