"""Frozen-base plus rank-r (LoRA) linear layer: forward pass and gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

Shapes: w0 (d_out, d_in), a (r, d_in), b (d_out, r), x (d_in,), dy (d_out,).
`w0` is frozen, so no gradient is computed for it. Inputs are never mutated.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]

__all__ = ["lora_forward_and_grads"]


def _dot(u: Vector, v: Vector) -> float:
    return math.fsum(ui * vi for ui, vi in zip(u, v))


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [_dot(row, v) for row in m]


def _scaled_outer(scale: float, u: Vector, v: Vector) -> list[list[float]]:
    return [[scale * ui * vj for vj in v] for ui in u]


def _check_matrix(name: str, m: Matrix, rows: int, cols: int) -> None:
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

    ``dy`` is the upstream gradient dL/dy. ``grad_a`` has the shape of ``a``
    and ``grad_b`` the shape of ``b``. Raises ``ValueError`` if the rank is
    zero or any shapes are inconsistent.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("a must have at least one row (rank r >= 1)")
    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("a", a, r, d_in)
    _check_matrix("b", b, d_out, r)

    scale = alpha / r
    ax = _matvec(a, x)  # (r,)

    y = [
        base + scale * delta
        for base, delta in zip(_matvec(w0, x), _matvec(b, ax))
    ]

    # b.T @ dy, shape (r,)
    bt_dy = [
        math.fsum(b_row[k] * g for b_row, g in zip(b, dy)) for k in range(r)
    ]

    grad_a = _scaled_outer(scale, bt_dy, x)
    grad_b = _scaled_outer(scale, dy, ax)
    return y, grad_a, grad_b
