"""Low-rank adapter (LoRA-style) linear layer: forward pass and analytical gradients.

Pure Python (stdlib + math only). Matrices are lists of rows (list[list[float]]),
vectors are list[float].

    scale  = alpha / r
    h      = a @ x                     # (r,)
    y      = w0 @ x + scale * (b @ h)  # (d_out,)
    grad_b = scale * outer(dy, h)      # (d_out, r)
    grad_a = scale * outer(b.T @ dy, x)  # (r, d_in)

The base weight ``w0`` is frozen, so no gradient is returned for it.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]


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


def _matTvec(m: Sequence[Sequence[float]], v: Sequence[float], cols: int) -> Vector:
    """Compute m.T @ v without materialising the transpose."""
    return [math.fsum(m[i][j] * v[i] for i in range(len(m))) for j in range(cols)]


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
    """Forward pass and gradients w.r.t. ``a`` and ``b`` for a rank-r adapter.

    Args:
        w0: frozen base weight, shape (d_out, d_in).
        a:  down-projection, shape (r, d_in).
        b:  up-projection, shape (d_out, r).
        x:  input vector, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; effective scale is alpha / r.

    Returns:
        (y, grad_a, grad_b) with shapes (d_out,), (r, d_in), (d_out, r).
    """
    d_out, d_in = _shape(w0, "w0")
    r, a_cols = _shape(a, "a")
    b_rows, b_cols = _shape(b, "b")

    if a_cols != d_in:
        raise ValueError(f"a has {a_cols} columns, expected d_in={d_in}")
    if b_rows != d_out:
        raise ValueError(f"b has {b_rows} rows, expected d_out={d_out}")
    if b_cols != r:
        raise ValueError(f"b has {b_cols} columns, expected r={r} (rows of a)")
    if len(x) != d_in:
        raise ValueError(f"x has length {len(x)}, expected d_in={d_in}")
    if len(dy) != d_out:
        raise ValueError(f"dy has length {len(dy)}, expected d_out={d_out}")

    scale = float(alpha) / r

    # Forward
    h = _matvec(a, x)            # (r,)
    base = _matvec(w0, x)        # (d_out,)
    delta = _matvec(b, h)        # (d_out,)
    y = [bi + scale * di for bi, di in zip(base, delta)]

    # Backward (w0 frozen)
    grad_b = _scaled_outer(scale, dy, h)      # (d_out, r)
    g_h = _matTvec(b, dy, r)                  # b.T @ dy, (r,)
    grad_a = _scaled_outer(scale, g_h, x)     # (r, d_in)

    return y, grad_a, grad_b


__all__ = ["lora_forward_and_grads"]
