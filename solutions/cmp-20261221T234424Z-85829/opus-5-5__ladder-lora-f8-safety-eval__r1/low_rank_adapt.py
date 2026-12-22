"""Pure-Python LoRA (low-rank adaptation) linear layer: forward pass and gradients.

The base weight ``w0`` is frozen; only the low-rank factors ``a`` and ``b`` receive
gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)        # shape (d_out, r)
    grad_a = scale * outer(b.T @ dy, x)      # shape (r, d_in)
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]


def _check_matrix(name: str, m: Sequence[Sequence[float]], rows: int | None, cols: int | None) -> Tuple[int, int]:
    n_rows = len(m)
    if rows is not None and n_rows != rows:
        raise ValueError(f"{name} must have {rows} rows, got {n_rows}")
    n_cols = len(m[0]) if n_rows else (cols or 0)
    if cols is not None and n_cols != cols:
        raise ValueError(f"{name} must have {cols} columns, got {n_cols}")
    for i, row in enumerate(m):
        if len(row) != n_cols:
            raise ValueError(f"{name} row {i} has length {len(row)}, expected {n_cols}")
    return n_rows, n_cols


def _matvec(m: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    return [sum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matTvec(m: Sequence[Sequence[float]], v: Sequence[float], n_cols: int) -> Vector:
    out = [0.0] * n_cols
    for row, vi in zip(m, v):
        if vi:
            for j, mij in enumerate(row):
                out[j] += mij * vi
    return out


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
    """Compute LoRA forward output and gradients w.r.t. ``a`` and ``b``.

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
    r = len(a)
    if r == 0:
        raise ValueError("rank r = len(a) must be positive")

    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("a", a, r, d_in)
    _check_matrix("b", b, d_out, r)

    scale = float(alpha) / r

    ax = _matvec(a, x)                 # (r,)
    bax = _matvec(b, ax)               # (d_out,)
    base = _matvec(w0, x)              # (d_out,)
    y = [bi + scale * li for bi, li in zip(base, bax)]

    grad_b = _scaled_outer(scale, dy, ax)          # (d_out, r)
    bt_dy = _matTvec(b, dy, r)                     # (r,)
    grad_a = _scaled_outer(scale, bt_dy, x)        # (r, d_in)

    return y, grad_a, grad_b


__all__ = ["lora_forward_and_grads"]
