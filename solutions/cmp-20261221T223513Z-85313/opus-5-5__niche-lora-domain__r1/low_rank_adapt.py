"""LoRA (low-rank adaptation) linear layer: forward pass and analytical gradients.

Pure Python (stdlib only). The base weight ``w0`` is frozen; only the low-rank
factors ``a`` (r x d_in) and ``b`` (d_out x r) receive gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)
"""

from __future__ import annotations

from typing import Sequence

Matrix = Sequence[Sequence[float]]
Vector = Sequence[float]


def _shape(m: Matrix, name: str) -> tuple[int, int]:
    rows = len(m)
    if rows == 0:
        raise ValueError(f"{name} must have at least one row")
    cols = len(m[0])
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(f"{name} is ragged: row {i} has length {len(row)}, expected {cols}")
    return rows, cols


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [sum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matvec_t(m: Matrix, v: Vector) -> list[float]:
    """Compute m.T @ v without materialising the transpose."""
    out = [0.0] * len(m[0])
    for vi, row in zip(v, m):
        if vi == 0.0:
            continue
        for j, mij in enumerate(row):
            out[j] += vi * mij
    return out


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
    """Forward pass and gradients for a frozen-base + rank-r LoRA linear layer.

    Args:
        w0: frozen base weight, shape (d_out, d_in).
        a: down-projection, shape (r, d_in).
        b: up-projection, shape (d_out, r).
        x: input vector, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; effective scale is alpha / r.

    Returns:
        (y, grad_a, grad_b) with y of length d_out, grad_a of shape (r, d_in),
        and grad_b of shape (d_out, r).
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

    scale = alpha / r

    # Forward.
    ax = _matvec(a, x)                       # (r,)
    bax = _matvec(b, ax)                     # (d_out,)
    base = _matvec(w0, x)                    # (d_out,)
    y = [bi + scale * li for bi, li in zip(base, bax)]

    # Backward (w0 is frozen, so no grad for it).
    grad_b = _scaled_outer(scale, dy, ax)    # (d_out, r)
    bt_dy = _matvec_t(b, dy)                 # (r,)
    grad_a = _scaled_outer(scale, bt_dy, x)  # (r, d_in)

    return y, grad_a, grad_b


__all__ = ["lora_forward_and_grads"]
