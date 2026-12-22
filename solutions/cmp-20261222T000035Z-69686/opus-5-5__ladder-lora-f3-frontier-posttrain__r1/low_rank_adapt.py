"""LoRA (low-rank adaptation) linear layer: forward pass and analytical gradients.

Pure Python (stdlib only). The base weight ``w0`` is frozen; only the low-rank
factors ``a`` (r x d_in) and ``b`` (d_out x r) receive gradients.

    scale  = alpha / r
    h      = a @ x                      # (r,)
    y      = w0 @ x + scale * (b @ h)   # (d_out,)
    grad_b = scale * outer(dy, h)       # (d_out, r)
    grad_a = scale * outer(b.T @ dy, x) # (r, d_in)
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]


def _check_matrix(name: str, m: Sequence[Sequence[float]], rows: int, cols: int) -> None:
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(f"{name}[{i}] must have {cols} columns, got {len(row)}")


def _matvec(m: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    return [math.fsum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matvec_t(m: Sequence[Sequence[float]], v: Sequence[float], cols: int) -> Vector:
    """Compute m.T @ v without materialising the transpose."""
    out = [0.0] * cols
    for row, vi in zip(m, v):
        if vi == 0.0:
            continue
        for j, mij in enumerate(row):
            out[j] += mij * vi
    return out


def _scaled_outer(u: Sequence[float], v: Sequence[float], s: float) -> Matrix:
    return [[s * ui * vj for vj in v] for ui in u]


def lora_forward_and_grads(
    w0: Sequence[Sequence[float]],
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    x: Sequence[float],
    dy: Sequence[float],
    alpha: float,
) -> Tuple[Vector, Matrix, Matrix]:
    """Return ``(y, grad_a, grad_b)`` for a LoRA linear layer.

    Args:
        w0: frozen base weight, shape (d_out, d_in).
        a: down-projection, shape (r, d_in).
        b: up-projection, shape (d_out, r).
        x: input vector, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; effective scale is alpha / r.
    """
    r = len(a)
    if r == 0:
        raise ValueError("rank r must be >= 1 (a has no rows)")
    d_in = len(x)
    d_out = len(dy)

    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("a", a, r, d_in)
    _check_matrix("b", b, d_out, r)

    scale = float(alpha) / r

    h = _matvec(a, x)                     # a @ x, shape (r,)
    base = _matvec(w0, x)                 # w0 @ x, shape (d_out,)
    delta = _matvec(b, h)                 # b @ h, shape (d_out,)
    y = [bi + scale * di for bi, di in zip(base, delta)]

    grad_b = _scaled_outer(dy, h, scale)  # (d_out, r)
    g = _matvec_t(b, dy, r)               # b.T @ dy, shape (r,)
    grad_a = _scaled_outer(g, x, scale)   # (r, d_in)

    return y, grad_a, grad_b


__all__ = ["lora_forward_and_grads"]
