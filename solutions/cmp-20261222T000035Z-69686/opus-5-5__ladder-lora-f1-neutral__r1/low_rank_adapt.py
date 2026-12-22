"""Low-rank incremental drift calibration of a linear sensor projection.

Frozen base matrix ``w0`` plus a rank-``r`` update ``scale * b @ a`` with
``scale = alpha / r``. Pure Python (stdlib + math only).

Forward:
    h = a @ x                       (length r)
    y = w0 @ x + scale * (b @ h)    (length d_out)

Gradients given upstream ``dy = dL/dy``:
    grad_b = scale * outer(dy, h)           shape (d_out, r)
    grad_a = scale * outer(b.T @ dy, x)     shape (r, d_in)
"""

import math
from typing import List, Sequence, Tuple

Matrix = List[List[float]]
Vector = List[float]


def _as_matrix(name: str, m: Sequence[Sequence[float]], rows: int, cols: int) -> Matrix:
    if len(m) != rows:
        raise ValueError(f"{name}: expected {rows} rows, got {len(m)}")
    out = []
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(f"{name}: row {i} has length {len(row)}, expected {cols}")
        out.append([float(v) for v in row])
    return out


def _as_vector(name: str, v: Sequence[float], n: int) -> Vector:
    if len(v) != n:
        raise ValueError(f"{name}: expected length {n}, got {len(v)}")
    return [float(t) for t in v]


def _matvec(m: Matrix, v: Vector) -> Vector:
    return [math.fsum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matT_vec(m: Matrix, v: Vector, ncols: int) -> Vector:
    """Compute m.T @ v without materialising the transpose."""
    return [math.fsum(m[i][j] * v[i] for i in range(len(m))) for j in range(ncols)]


def _scaled_outer(s: float, u: Vector, v: Vector) -> Matrix:
    return [[s * ui * vj for vj in v] for ui in u]


def lora_forward_and_grads(
    w0: Sequence[Sequence[float]],
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    x: Sequence[float],
    dy: Sequence[float],
    alpha: float,
) -> Tuple[Vector, Matrix, Matrix]:
    """Forward pass and gradients of a frozen-base + rank-r linear layer.

    Args:
        w0: frozen base weights, shape (d_out, d_in).
        a:  down-projection, shape (r, d_in).
        b:  up-projection, shape (d_out, r).
        x:  input vector, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: scaling numerator; effective scale is alpha / r.

    Returns:
        (y, grad_a, grad_b) with y of length d_out, grad_a of shape
        (r, d_in) and grad_b of shape (d_out, r).

    Raises:
        ValueError: on inconsistent shapes or r == 0.
    """
    d_out = len(w0)
    if d_out == 0:
        raise ValueError("w0 must have at least one row")
    d_in = len(w0[0])
    r = len(a)
    if r == 0:
        raise ValueError("rank r = len(a) must be >= 1 (scale = alpha / r)")

    w0m = _as_matrix("w0", w0, d_out, d_in)
    am = _as_matrix("a", a, r, d_in)
    bm = _as_matrix("b", b, d_out, r)
    xv = _as_vector("x", x, d_in)
    dyv = _as_vector("dy", dy, d_out)

    scale = float(alpha) / r

    h = _matvec(am, xv)              # a @ x, length r
    base = _matvec(w0m, xv)          # w0 @ x, length d_out
    delta = _matvec(bm, h)           # b @ h, length d_out
    y = [bi + scale * di for bi, di in zip(base, delta)]

    grad_b = _scaled_outer(scale, dyv, h)       # (d_out, r)
    bt_dy = _matT_vec(bm, dyv, r)               # b.T @ dy, length r
    grad_a = _scaled_outer(scale, bt_dy, xv)    # (r, d_in)

    return y, grad_a, grad_b


__all__ = ["lora_forward_and_grads"]
