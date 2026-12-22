"""Low-rank adapter (LoRA-style) linear layer: forward pass and analytical gradients.

Pure Python (stdlib + math only). The base weight ``w0`` is frozen; only the
low-rank factors ``a`` (r x d_in) and ``b`` (d_out x r) receive gradients.

    scale  = alpha / r
    h      = a @ x                         (length r)
    y      = w0 @ x + scale * (b @ h)      (length d_out)
    grad_b = scale * outer(dy, h)          (d_out x r)
    grad_a = scale * outer(b.T @ dy, x)    (r x d_in)
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]

__all__ = ["lora_forward_and_grads"]


def _shape(m: Sequence[Sequence[float]], name: str) -> Tuple[int, int]:
    rows = len(m)
    if rows == 0:
        raise ValueError(f"{name} must have at least one row")
    cols = len(m[0])
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(
                f"{name} is ragged: row 0 has {cols} columns, row {i} has {len(row)}"
            )
    return rows, cols


def _matvec(m: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    return [math.fsum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matTvec(m: Sequence[Sequence[float]], v: Sequence[float], ncols: int) -> Vector:
    # (m.T @ v)[j] = sum_i m[i][j] * v[i]
    return [math.fsum(m[i][j] * v[i] for i in range(len(m))) for j in range(ncols)]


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
    """Forward pass and gradients for a frozen-base + rank-r adapter linear layer.

    Args:
        w0: frozen base weight, shape (d_out, d_in).
        a: down-projection, shape (r, d_in).
        b: up-projection, shape (d_out, r).
        x: input vector, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: adapter scaling numerator; effective scale is alpha / r.

    Returns:
        (y, grad_a, grad_b) with y of length d_out, grad_a of shape (r, d_in),
        and grad_b of shape (d_out, r).
    """
    d_out, d_in = _shape(w0, "w0")
    r, a_in = _shape(a, "a")
    b_out, b_r = _shape(b, "b")

    if a_in != d_in:
        raise ValueError(f"a has {a_in} columns, expected d_in={d_in}")
    if b_out != d_out:
        raise ValueError(f"b has {b_out} rows, expected d_out={d_out}")
    if b_r != r:
        raise ValueError(f"b has {b_r} columns, expected r={r}")
    if len(x) != d_in:
        raise ValueError(f"x has length {len(x)}, expected d_in={d_in}")
    if len(dy) != d_out:
        raise ValueError(f"dy has length {len(dy)}, expected d_out={d_out}")

    scale = float(alpha) / r

    # Forward.
    h = _matvec(a, x)                # a @ x, length r
    base = _matvec(w0, x)            # w0 @ x, length d_out
    delta = _matvec(b, h)            # b @ h, length d_out
    y = [bi + scale * di for bi, di in zip(base, delta)]

    # Backward (w0 frozen: no gradient).
    grad_b = _scaled_outer(scale, dy, h)        # (d_out, r)
    g_h = _matTvec(b, dy, r)                    # b.T @ dy, length r
    grad_a = _scaled_outer(scale, g_h, x)       # (r, d_in)

    return y, grad_a, grad_b
