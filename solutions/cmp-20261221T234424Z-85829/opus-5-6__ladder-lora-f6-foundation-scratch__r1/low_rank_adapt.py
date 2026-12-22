"""Low-rank adapter (LoRA-style) linear layer: forward pass and analytical gradients.

Pure Python (stdlib + math only).

Given a frozen base weight ``w0`` (d_out x d_in), adapter factors ``a`` (r x d_in)
and ``b`` (d_out x r), an input vector ``x`` (d_in), an upstream gradient ``dy``
(d_out) and a scalar ``alpha``:

    scale  = alpha / r
    h      = a @ x                       # (r,)
    y      = w0 @ x + scale * (b @ h)    # (d_out,)
    grad_b = scale * outer(dy, h)        # (d_out, r)
    grad_a = scale * outer(b.T @ dy, x)  # (r, d_in)
"""

from __future__ import annotations

import math
from typing import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


def _shape(m: Matrix, name: str) -> tuple[int, int]:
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


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [math.fsum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matTvec(m: Matrix, v: Vector) -> list[float]:
    """Compute m.T @ v without materialising the transpose."""
    cols = len(m[0])
    return [math.fsum(m[i][j] * v[i] for i in range(len(m))) for j in range(cols)]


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
    """Forward pass and gradients for a frozen-base + rank-r adapter linear layer.

    Returns ``(y, grad_a, grad_b)`` where ``y`` has length d_out, ``grad_a`` has
    shape (r, d_in) and ``grad_b`` has shape (d_out, r). ``w0`` is treated as
    frozen, so no gradient is returned for it.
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

    scale = alpha / r

    # Forward.
    h = _matvec(a, x)          # a @ x, shape (r,)
    base = _matvec(w0, x)      # w0 @ x, shape (d_out,)
    delta = _matvec(b, h)      # b @ (a @ x), shape (d_out,)
    y = [bi + scale * di for bi, di in zip(base, delta)]

    # Backward (w.r.t. adapter factors only).
    grad_b = _scaled_outer(scale, dy, h)   # (d_out, r)
    g = _matTvec(b, dy)                    # b.T @ dy, shape (r,)
    grad_a = _scaled_outer(scale, g, x)    # (r, d_in)

    return y, grad_a, grad_b


__all__ = ["lora_forward_and_grads"]
