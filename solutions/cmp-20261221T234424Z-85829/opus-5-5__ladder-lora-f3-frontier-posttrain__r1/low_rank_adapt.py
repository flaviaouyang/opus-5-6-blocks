"""LoRA (low-rank adaptation) linear layer: forward pass and analytical gradients.

Pure Python (stdlib + math only). The base weight ``w0`` is frozen; only the
low-rank factors ``a`` (r x d_in) and ``b`` (d_out x r) receive gradients.

    scale  = alpha / r
    h      = a @ x                      (length r)
    y      = w0 @ x + scale * (b @ h)   (length d_out)
    grad_b = scale * outer(dy, h)       (d_out x r)
    grad_a = scale * outer(b.T @ dy, x) (r x d_in)
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]

__all__ = ["lora_forward_and_grads"]


def _check_matrix(name: str, m: Sequence[Sequence[float]], rows: int | None, cols: int | None) -> Tuple[int, int]:
    """Validate that ``m`` is a rectangular matrix; optionally enforce its shape."""
    n_rows = len(m)
    if rows is not None and n_rows != rows:
        raise ValueError(f"{name} must have {rows} rows, got {n_rows}")
    n_cols = len(m[0]) if n_rows else (cols if cols is not None else 0)
    for i, row in enumerate(m):
        if len(row) != n_cols:
            raise ValueError(f"{name} is ragged: row {i} has length {len(row)}, expected {n_cols}")
    if cols is not None and n_cols != cols:
        raise ValueError(f"{name} must have {cols} columns, got {n_cols}")
    return n_rows, n_cols


def _matvec(m: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    return [math.fsum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matvec_t(m: Sequence[Sequence[float]], v: Sequence[float], n_cols: int) -> Vector:
    """Compute m.T @ v without materializing the transpose."""
    return [math.fsum(m[i][j] * v[i] for i in range(len(m))) for j in range(n_cols)]


def _scaled_outer(s: float, u: Sequence[float], v: Sequence[float]) -> Matrix:
    return [[s * ui * vj for vj in v] for ui in u]


def lora_forward_and_grads(
    w0: Sequence[Sequence[float]],
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    x: Sequence[float],
    dy: Sequence[float],
    alpha: float,
) -> Tuple[Vector, Matrix, Matrix]:
    """LoRA forward pass plus gradients w.r.t. the adapter factors.

    Args:
        w0: frozen base weight, shape (d_out, d_in).
        a: down-projection, shape (r, d_in).
        b: up-projection, shape (d_out, r).
        x: input vector, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; effective scale is alpha / r.

    Returns:
        (y, grad_a, grad_b) with shapes (d_out,), (r, d_in), (d_out, r).
    """
    d_in = len(x)
    d_out = len(dy)
    r, _ = _check_matrix("a", a, None, d_in)
    if r == 0:
        raise ValueError("rank r must be >= 1 (a has zero rows)")
    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("b", b, d_out, r)

    scale = float(alpha) / r

    h = _matvec(a, x)                       # a @ x, length r
    base = _matvec(w0, x)                   # w0 @ x, length d_out
    delta = _matvec(b, h)                   # b @ h, length d_out
    y = [bi + scale * di for bi, di in zip(base, delta)]

    grad_b = _scaled_outer(scale, dy, h)    # (d_out, r)
    bt_dy = _matvec_t(b, dy, r)             # b.T @ dy, length r
    grad_a = _scaled_outer(scale, bt_dy, x)  # (r, d_in)

    return y, grad_a, grad_b
