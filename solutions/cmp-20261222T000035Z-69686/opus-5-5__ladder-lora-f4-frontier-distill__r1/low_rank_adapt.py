"""Pure-Python LoRA linear layer: forward pass and analytical gradients.

y      = W0 @ x + scale * (B @ (A @ x)),   scale = alpha / r
grad_B = scale * outer(dy, A @ x)          shape (d_out, r)
grad_A = scale * outer(B.T @ dy, x)        shape (r, d_in)

W0 is frozen, so no gradient is returned for it.
"""

from __future__ import annotations

import math
from typing import Sequence

Matrix = Sequence[Sequence[float]]
Vector = Sequence[float]


def _shape(m: Matrix, name: str) -> tuple[int, int]:
    rows = len(m)
    if rows == 0:
        raise ValueError(f"{name} must have at least one row")
    cols = len(m[0])
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(f"{name} is ragged: row {i} has length {len(row)}, expected {cols}")
    return rows, cols


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [math.fsum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matTvec(m: Matrix, v: Vector, n_cols: int) -> list[float]:
    """Compute m.T @ v without materialising the transpose."""
    return [math.fsum(m[i][j] * v[i] for i in range(len(m))) for j in range(n_cols)]


def _scaled_outer(s: float, u: Vector, v: Vector) -> list[list[float]]:
    return [[s * ui * vj for vj in v] for ui in u]


def lora_forward_and_grads(
    w0: Matrix,
    a: Matrix,
    b: Matrix,
    x: Vector,
    dy: Vector,
    alpha: float,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Return (y, grad_a, grad_b) for a frozen-base + rank-r LoRA linear layer.

    Shapes: w0 (d_out, d_in), a (r, d_in), b (d_out, r), x (d_in,), dy (d_out,).
    """
    d_out, d_in = _shape(w0, "w0")
    r, a_in = _shape(a, "a")
    b_out, b_r = _shape(b, "b")

    if a_in != d_in:
        raise ValueError(f"a has {a_in} columns, expected d_in={d_in}")
    if b_out != d_out or b_r != r:
        raise ValueError(f"b has shape ({b_out}, {b_r}), expected ({d_out}, {r})")
    if len(x) != d_in:
        raise ValueError(f"x has length {len(x)}, expected d_in={d_in}")
    if len(dy) != d_out:
        raise ValueError(f"dy has length {len(dy)}, expected d_out={d_out}")

    scale = alpha / r

    ax = _matvec(a, x)                       # (r,)
    base = _matvec(w0, x)                    # (d_out,)
    bax = _matvec(b, ax)                     # (d_out,)
    y = [yb + scale * yl for yb, yl in zip(base, bax)]

    grad_b = _scaled_outer(scale, dy, ax)    # (d_out, r)
    bt_dy = _matTvec(b, dy, r)               # (r,)
    grad_a = _scaled_outer(scale, bt_dy, x)  # (r, d_in)

    return y, grad_a, grad_b
