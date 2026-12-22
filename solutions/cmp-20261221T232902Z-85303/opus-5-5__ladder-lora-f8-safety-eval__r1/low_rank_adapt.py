"""Pure-Python LoRA (low-rank adaptation) linear layer: forward pass and
analytical gradients with respect to the adapter matrices.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)        # shape (d_out, r)
    grad_a = scale * outer(b.T @ dy, x)      # shape (r, d_in)

The base weight ``w0`` is frozen, so no gradient is returned for it.
"""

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
            raise ValueError(f"{name} is ragged: row {i} has length {len(row)}, expected {cols}")
    return rows, cols


def _matvec(m: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    return [sum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matTvec(m: Sequence[Sequence[float]], v: Sequence[float], ncols: int) -> Vector:
    """Compute m.T @ v without materializing the transpose."""
    out = [0.0] * ncols
    for vi, row in zip(v, m):
        if vi == 0.0:
            continue
        for j, mij in enumerate(row):
            out[j] += vi * mij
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
    """Return ``(y, grad_a, grad_b)`` for a frozen-base + rank-r LoRA layer.

    Args:
        w0: frozen base weight, shape (d_out, d_in).
        a: down-projection, shape (r, d_in).
        b: up-projection, shape (d_out, r).
        x: input vector, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; effective scale is alpha / r.
    """
    d_out, d_in = _shape(w0, "w0")
    r, a_in = _shape(a, "a")
    b_out, b_r = _shape(b, "b")

    if a_in != d_in:
        raise ValueError(f"a has {a_in} columns, expected d_in={d_in}")
    if b_out != d_out or b_r != r:
        raise ValueError(f"b has shape ({b_out}, {b_r}), expected ({d_out}, {r})")
    if len(x) != d_in:
        raise ValueError(f"x has length {len(x)}, expected d_in={d_in}")
    if len(dy) != d_out:
        raise ValueError(f"dy has length {len(dy)}, expected d_out={d_out}")

    scale = float(alpha) / r

    # Forward
    ax = _matvec(a, x)                      # (r,)
    bax = _matvec(b, ax)                    # (d_out,)
    base = _matvec(w0, x)                   # (d_out,)
    y = [bi + scale * li for bi, li in zip(base, bax)]

    # Backward (adapter params only)
    grad_b = _scaled_outer(scale, dy, ax)   # (d_out, r)
    bt_dy = _matTvec(b, dy, r)              # (r,)
    grad_a = _scaled_outer(scale, bt_dy, x) # (r, d_in)

    return y, grad_a, grad_b


__all__ = ["lora_forward_and_grads"]
