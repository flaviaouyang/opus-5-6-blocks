"""Affine (scale / zero-point) quantization of floats to unsigned integers."""

import math


def _rnd(x):
    """Round to nearest integer, with ties going toward +infinity."""
    return math.floor(x + 0.5)


def _clamp(x, lo, hi):
    return max(lo, min(x, hi))


def quantize(values, bits):
    """Quantize ``values`` to unsigned ``bits``-wide integers.

    The quantized range always includes 0.0, which maps exactly to
    ``zero_point``. Returns ``(q, scale, zero_point)``.

    Raises ValueError if ``values`` is empty.
    """
    if len(values) == 0:
        raise ValueError("values must not be empty")

    lo = min(min(values), 0.0)
    hi = max(max(values), 0.0)
    qmax = 2**bits - 1
    scale = 1.0 if hi == lo else (hi - lo) / qmax
    zero_point = _clamp(_rnd(-lo / scale), 0, qmax)
    q = [_clamp(_rnd(v / scale) + zero_point, 0, qmax) for v in values]
    return q, scale, zero_point


def dequantize(q, scale, zero_point):
    """Map quantized integers back to approximate float values."""
    return [scale * (qi - zero_point) for qi in q]
