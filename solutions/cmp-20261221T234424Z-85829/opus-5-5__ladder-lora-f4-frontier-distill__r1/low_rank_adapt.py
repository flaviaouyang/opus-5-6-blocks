"""Pure-Python LoRA linear layer: forward pass and analytical gradients.

y      = W0 @ x + scale * (B @ (A @ x)),   scale = alpha / r
grad_B = scale * outer(dy, A @ x)          shape (d_out, r)
grad_A = scale * outer(B.T @ dy, x)        shape (r, d_in)

W0 is frozen, so no gradient is computed for it.
"""

from typing import List, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]


def _matvec(m: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    return [sum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matTvec(m: Sequence[Sequence[float]], v: Sequence[float], n_cols: int) -> Vector:
    out = [0.0] * n_cols
    for vi, row in zip(v, m):
        if vi:
            for j, mij in enumerate(row):
                out[j] += vi * mij
    return out


def _scaled_outer(u: Sequence[float], v: Sequence[float], s: float) -> Matrix:
    return [[s * ui * vj for vj in v] for ui in u]


def _check_shape(name: str, m: Sequence[Sequence[float]], rows: int, cols: int) -> None:
    if len(m) != rows or any(len(row) != cols for row in m):
        raise ValueError(f"{name} must have shape ({rows}, {cols})")


def lora_forward_and_grads(
    w0: Sequence[Sequence[float]],
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    x: Sequence[float],
    dy: Sequence[float],
    alpha: float,
) -> Tuple[Vector, Matrix, Matrix]:
    """Return (y, grad_a, grad_b) for a frozen-base + rank-r LoRA linear layer.

    Shapes: w0 (d_out, d_in), a (r, d_in), b (d_out, r), x (d_in,), dy (d_out,).
    """
    r = len(a)
    if r == 0:
        raise ValueError("rank r must be >= 1 (a must have at least one row)")
    d_in = len(x)
    d_out = len(dy)
    _check_shape("w0", w0, d_out, d_in)
    _check_shape("a", a, r, d_in)
    _check_shape("b", b, d_out, r)

    scale = float(alpha) / r

    ax = _matvec(a, x)                      # (r,)
    bax = _matvec(b, ax)                    # (d_out,)
    base = _matvec(w0, x)                   # (d_out,)
    y = [bi + scale * li for bi, li in zip(base, bax)]

    grad_b = _scaled_outer(dy, ax, scale)   # (d_out, r)
    bt_dy = _matTvec(b, dy, r)              # (r,)
    grad_a = _scaled_outer(bt_dy, x, scale)  # (r, d_in)

    return y, grad_a, grad_b


__all__ = ["lora_forward_and_grads"]
