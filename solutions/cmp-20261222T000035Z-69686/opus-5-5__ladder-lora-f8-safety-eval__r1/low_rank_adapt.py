"""Pure-Python LoRA (low-rank adaptation) linear layer: forward pass and
analytical gradients with respect to the adapter matrices.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)        # shape (d_out, r)
    grad_a = scale * outer(b.T @ dy, x)      # shape (r, d_in)

The base weight ``w0`` is treated as frozen (no gradient is returned for it).
Only the standard library is used.
"""

from __future__ import annotations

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
    return [sum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matTvec(m: Sequence[Sequence[float]], v: Sequence[float], cols: int) -> Vector:
    out = [0.0] * cols
    for row, vi in zip(m, v):
        if vi == 0.0:
            continue
        for j in range(cols):
            out[j] += row[j] * vi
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
    """Compute the LoRA forward output and gradients w.r.t. ``a`` and ``b``.

    Args:
        w0: frozen base weight, shape (d_out, d_in).
        a:  down-projection, shape (r, d_in).
        b:  up-projection, shape (d_out, r).
        x:  input vector, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; effective scale is alpha / r.

    Returns:
        (y, grad_a, grad_b) with y of length d_out, grad_a of shape
        (r, d_in) and grad_b of shape (d_out, r).
    """
    d_out, d_in = _shape(w0, "w0")
    r, a_cols = _shape(a, "a")
    b_rows, b_cols = _shape(b, "b")

    if a_cols != d_in:
        raise ValueError(f"a has {a_cols} columns, expected d_in={d_in}")
    if b_rows != d_out or b_cols != r:
        raise ValueError(f"b has shape ({b_rows}, {b_cols}), expected ({d_out}, {r})")
    if len(x) != d_in:
        raise ValueError(f"x has length {len(x)}, expected d_in={d_in}")
    if len(dy) != d_out:
        raise ValueError(f"dy has length {len(dy)}, expected d_out={d_out}")

    scale = float(alpha) / r

    # Forward.
    h = _matvec(a, x)                 # (r,)    a @ x
    base = _matvec(w0, x)             # (d_out,) w0 @ x
    delta = _matvec(b, h)             # (d_out,) b @ (a @ x)
    y = [bi + scale * di for bi, di in zip(base, delta)]

    # Backward (w0 frozen).
    grad_b = _scaled_outer(scale, dy, h)   # (d_out, r)
    g = _matTvec(b, dy, r)                 # (r,)    b.T @ dy
    grad_a = _scaled_outer(scale, g, x)    # (r, d_in)

    return y, grad_a, grad_b


__all__ = ["lora_forward_and_grads"]
