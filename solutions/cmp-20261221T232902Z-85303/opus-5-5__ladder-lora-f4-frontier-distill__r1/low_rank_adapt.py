"""Pure-Python LoRA (low-rank adaptation) linear layer: forward pass and gradients.

Layer:  y = W0 @ x + (alpha / r) * B @ (A @ x)

Shapes:
    w0: (d_out, d_in)   frozen base weight
    a:  (r, d_in)       trainable down-projection
    b:  (d_out, r)      trainable up-projection
    x:  (d_in,)         input vector
    dy: (d_out,)        upstream gradient dL/dy

Gradients (W0 is frozen, so no gradient is returned for it):
    grad_b = scale * outer(dy, A @ x)        -> (d_out, r)
    grad_a = scale * outer(B.T @ dy, x)      -> (r, d_in)
"""

from __future__ import annotations

import math
from typing import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]

__all__ = ["lora_forward_and_grads"]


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


def _matvec_t(m: Matrix, v: Vector, n_cols: int) -> list[float]:
    """Compute m.T @ v without materializing the transpose."""
    return [math.fsum(m[i][j] * v[i] for i in range(len(m))) for j in range(n_cols)]


def _scaled_outer(u: Vector, v: Vector, s: float) -> list[list[float]]:
    return [[s * ui * vj for vj in v] for ui in u]


def lora_forward_and_grads(
    w0: Matrix,
    a: Matrix,
    b: Matrix,
    x: Vector,
    dy: Vector,
    alpha: float,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Return ``(y, grad_a, grad_b)`` for a frozen-base + rank-r LoRA linear layer."""
    d_out, d_in = _shape(w0, "w0")
    r, a_cols = _shape(a, "a")
    b_rows, b_cols = _shape(b, "b")

    if a_cols != d_in:
        raise ValueError(f"a must have shape (r, {d_in}); got ({r}, {a_cols})")
    if (b_rows, b_cols) != (d_out, r):
        raise ValueError(f"b must have shape ({d_out}, {r}); got ({b_rows}, {b_cols})")
    if len(x) != d_in:
        raise ValueError(f"x must have length {d_in}; got {len(x)}")
    if len(dy) != d_out:
        raise ValueError(f"dy must have length {d_out}; got {len(dy)}")

    scale = float(alpha) / r

    # Forward.
    ax = _matvec(a, x)                       # (r,)
    bax = _matvec(b, ax)                     # (d_out,)
    base = _matvec(w0, x)                    # (d_out,)
    y = [bi + scale * li for bi, li in zip(base, bax)]

    # Backward (W0 frozen).
    grad_b = _scaled_outer(dy, ax, scale)    # (d_out, r)
    bt_dy = _matvec_t(b, dy, r)              # (r,)
    grad_a = _scaled_outer(bt_dy, x, scale)  # (r, d_in)

    return y, grad_a, grad_b
