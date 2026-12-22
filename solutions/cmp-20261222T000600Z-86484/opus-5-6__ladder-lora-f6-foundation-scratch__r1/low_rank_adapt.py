"""Low-rank adapter (LoRA-style) linear layer: forward pass and analytical gradients.

Pure Python (stdlib + math only). Matrices are lists of row lists.

    scale  = alpha / r
    h      = a @ x                      # (r,)
    y      = w0 @ x + scale * (b @ h)   # (d_out,)
    grad_b = scale * outer(dy, h)       # (d_out, r)
    grad_a = scale * outer(b.T @ dy, x) # (r, d_in)

The base weight ``w0`` is treated as frozen, so no gradient is returned for it.
"""

from __future__ import annotations

import math
from typing import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]

__all__ = ["lora_forward_and_grads"]


def _check_matrix(name: str, m: Matrix, rows: int | None, cols: int | None) -> tuple[int, int]:
    n_rows = len(m)
    if rows is not None and n_rows != rows:
        raise ValueError(f"{name} has {n_rows} rows, expected {rows}")
    n_cols = len(m[0]) if n_rows else (cols or 0)
    if cols is not None and n_cols != cols:
        raise ValueError(f"{name} has {n_cols} columns, expected {cols}")
    for i, row in enumerate(m):
        if len(row) != n_cols:
            raise ValueError(f"{name} row {i} has length {len(row)}, expected {n_cols}")
    return n_rows, n_cols


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [math.fsum(m_ij * v_j for m_ij, v_j in zip(row, v)) for row in m]


def _matvec_t(m: Matrix, v: Vector, n_cols: int) -> list[float]:
    """Compute m.T @ v without materialising the transpose."""
    return [math.fsum(m[i][j] * v[i] for i in range(len(m))) for j in range(n_cols)]


def _scaled_outer(scale: float, u: Vector, v: Vector) -> list[list[float]]:
    return [[scale * u_i * v_j for v_j in v] for u_i in u]


def lora_forward_and_grads(
    w0: Matrix,
    a: Matrix,
    b: Matrix,
    x: Vector,
    dy: Vector,
    alpha: float,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Forward pass and gradients for a frozen-base + rank-r adapter linear layer.

    Args:
        w0: Frozen base weight, shape (d_out, d_in).
        a: Down-projection, shape (r, d_in).
        b: Up-projection, shape (d_out, r).
        x: Input vector, length d_in.
        dy: Upstream gradient dL/dy, length d_out.
        alpha: Adapter scaling numerator; effective scale is alpha / r.

    Returns:
        (y, grad_a, grad_b) with shapes (d_out,), (r, d_in), (d_out, r).
    """
    d_in = len(x)
    d_out = len(dy)
    if d_in == 0 or d_out == 0:
        raise ValueError("x and dy must be non-empty")
    r, _ = _check_matrix("a", a, None, d_in)
    if r == 0:
        raise ValueError("rank r must be positive (a has no rows)")
    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("b", b, d_out, r)

    scale = alpha / r

    h = _matvec(a, x)                      # a @ x, shape (r,)
    base = _matvec(w0, x)                  # w0 @ x, shape (d_out,)
    delta = _matvec(b, h)                  # b @ h, shape (d_out,)
    y = [base_i + scale * delta_i for base_i, delta_i in zip(base, delta)]

    grad_b = _scaled_outer(scale, dy, h)   # (d_out, r)
    bt_dy = _matvec_t(b, dy, r)            # b.T @ dy, shape (r,)
    grad_a = _scaled_outer(scale, bt_dy, x)  # (r, d_in)

    return y, grad_a, grad_b
