"""Frozen-base plus rank-r low-rank adapter linear layer (pure Python).

Forward:
    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
Gradients (given upstream dy = dL/dy):
    grad_b = scale * outer(dy, a @ x)        shape (d_out, r)
    grad_a = scale * outer(b.T @ dy, x)      shape (r, d_in)

w0 is treated as frozen; no gradient is computed for it.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]

__all__ = ["lora_forward_and_grads"]


def _check_matrix(name: str, m: Sequence[Sequence[float]], rows: int, cols: int) -> None:
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(f"{name} row {i} must have length {cols}, got {len(row)}")


def _matvec(m: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    return [math.fsum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matTvec(m: Sequence[Sequence[float]], v: Sequence[float], cols: int) -> Vector:
    """Compute m.T @ v where m has shape (len(v), cols)."""
    return [math.fsum(m[i][j] * v[i] for i in range(len(v))) for j in range(cols)]


def lora_forward_and_grads(
    w0: Sequence[Sequence[float]],
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    x: Sequence[float],
    dy: Sequence[float],
    alpha: float,
) -> Tuple[Vector, Matrix, Matrix]:
    """Return (y, grad_a, grad_b) for the frozen-base + rank-r adapter layer.

    Shapes: w0 (d_out, d_in), a (r, d_in), b (d_out, r), x (d_in,), dy (d_out,).
    Raises ValueError on shape mismatch or r == 0 (scale = alpha / r undefined).
    """
    d_out = len(w0)
    if d_out == 0:
        raise ValueError("w0 must have at least one row")
    d_in = len(w0[0])
    r = len(a)
    if r == 0:
        raise ValueError("rank r = len(a) must be >= 1 (scale = alpha / r)")

    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("a", a, r, d_in)
    _check_matrix("b", b, d_out, r)
    if len(x) != d_in:
        raise ValueError(f"x must have length {d_in}, got {len(x)}")
    if len(dy) != d_out:
        raise ValueError(f"dy must have length {d_out}, got {len(dy)}")

    scale = float(alpha) / r

    ax = _matvec(a, x)                    # (r,)
    base = _matvec(w0, x)                 # (d_out,)
    bax = _matvec(b, ax)                  # (d_out,)
    y = [base_i + scale * d_i for base_i, d_i in zip(base, bax)]

    btdy = _matTvec(b, dy, r)             # (r,)
    grad_b = [[scale * dy_i * ax_k for ax_k in ax] for dy_i in dy]
    grad_a = [[scale * g_k * x_j for x_j in x] for g_k in btdy]

    return y, grad_a, grad_b
