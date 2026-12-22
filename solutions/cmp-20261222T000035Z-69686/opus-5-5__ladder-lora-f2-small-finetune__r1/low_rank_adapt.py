"""Pure-Python LoRA (low-rank adaptation) linear layer: forward pass and gradients.

The layer computes

    y = W0 @ x + (alpha / r) * B @ (A @ x)

where W0 (d_out, d_in) is frozen and only A (r, d_in) and B (d_out, r) are
trained. Given the upstream gradient dy = dL/dy, the gradients are

    grad_B = scale * outer(dy, A @ x)        # (d_out, r)
    grad_A = scale * outer(B.T @ dy, x)      # (r, d_in)

Matrices are lists of row lists; vectors are flat lists of floats.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

Vector = List[float]
Matrix = List[List[float]]


def _shape(m: Sequence[Sequence[float]], name: str) -> Tuple[int, int]:
    rows = len(m)
    if rows == 0:
        return 0, 0
    cols = len(m[0])
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(
                f"{name} is ragged: row 0 has {cols} columns, row {i} has {len(row)}"
            )
    return rows, cols


def _matvec(m: Sequence[Sequence[float]], v: Sequence[float]) -> Vector:
    return [sum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matTvec(m: Sequence[Sequence[float]], v: Sequence[float], n_cols: int) -> Vector:
    """Compute m.T @ v without materializing the transpose."""
    out = [0.0] * n_cols
    for row, vi in zip(m, v):
        if vi == 0.0:
            continue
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
    """Forward pass and gradients of a LoRA linear layer.

    Args:
        w0: frozen base weight, shape (d_out, d_in).
        a: LoRA down-projection, shape (r, d_in).
        b: LoRA up-projection, shape (d_out, r).
        x: input vector, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; effective scale is alpha / r.

    Returns:
        (y, grad_a, grad_b) with y of length d_out, grad_a of shape (r, d_in),
        grad_b of shape (d_out, r).
    """
    d_out, d_in = _shape(w0, "w0")
    r, a_cols = _shape(a, "a")
    b_rows, b_cols = _shape(b, "b")

    if r == 0:
        raise ValueError("rank r must be >= 1 (a has no rows)")
    if d_out == 0 or d_in == 0:
        raise ValueError(f"w0 must be non-empty, got shape ({d_out}, {d_in})")
    if a_cols != d_in:
        raise ValueError(f"a has shape ({r}, {a_cols}); expected ({r}, {d_in})")
    if (b_rows, b_cols) != (d_out, r):
        raise ValueError(f"b has shape ({b_rows}, {b_cols}); expected ({d_out}, {r})")
    if len(x) != d_in:
        raise ValueError(f"x has length {len(x)}; expected {d_in}")
    if len(dy) != d_out:
        raise ValueError(f"dy has length {len(dy)}; expected {d_out}")

    scale = float(alpha) / r

    # Forward.
    ax = _matvec(a, x)                    # (r,)
    bax = _matvec(b, ax)                  # (d_out,)
    base = _matvec(w0, x)                 # (d_out,)
    y = [bi + scale * li for bi, li in zip(base, bax)]

    # Backward (w0 is frozen, so no grad for it).
    grad_b = _scaled_outer(scale, dy, ax)             # (d_out, r)
    bt_dy = _matTvec(b, dy, r)                        # (r,)
    grad_a = _scaled_outer(scale, bt_dy, x)           # (r, d_in)

    return y, grad_a, grad_b


__all__ = ["lora_forward_and_grads"]
