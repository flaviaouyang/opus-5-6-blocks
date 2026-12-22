"""Frozen-base plus rank-r linear layer: forward pass and analytical gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

Shapes: w0 (d_out, d_in), a (r, d_in), b (d_out, r), x (d_in,), dy (d_out,).
Matrices are lists of rows. Inputs are never modified.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


def _dot(u: Vector, v: Vector) -> float:
    return math.fsum(ui * vi for ui, vi in zip(u, v))


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [_dot(row, v) for row in m]


def _scaled_outer(s: float, u: Vector, v: Vector) -> list[list[float]]:
    return [[s * ui * vj for vj in v] for ui in u]


def _check_shape(name: str, m: Matrix, rows: int, cols: int) -> None:
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(
                f"{name} row {i} must have length {cols}, got {len(row)}"
            )


def lora_forward_and_grads(
    w0: Matrix,
    a: Matrix,
    b: Matrix,
    x: Vector,
    dy: Vector,
    alpha: float,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Return ``(y, grad_a, grad_b)`` for a single input vector.

    ``dy`` is the upstream gradient dL/dy. ``w0`` is frozen, so no gradient is
    returned for it. Raises ValueError on inconsistent shapes or r == 0.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("rank must be at least 1 (a has no rows)")
    _check_shape("w0", w0, d_out, d_in)
    _check_shape("a", a, r, d_in)
    _check_shape("b", b, d_out, r)

    scale = alpha / r

    ax = _matvec(a, x)
    y = [base + scale * low for base, low in zip(_matvec(w0, x), _matvec(b, ax))]

    bt_dy = [_dot(col, dy) for col in zip(*b)] if d_out else [0.0] * r
    grad_a = _scaled_outer(scale, bt_dy, x)
    grad_b = _scaled_outer(scale, dy, ax)

    return y, grad_a, grad_b
