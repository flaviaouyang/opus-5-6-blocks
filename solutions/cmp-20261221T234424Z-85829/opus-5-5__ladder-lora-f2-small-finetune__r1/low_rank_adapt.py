"""Pure-Python LoRA (low-rank adaptation) linear layer: forward pass and gradients.

The base weight ``w0`` is frozen; only the low-rank factors ``a`` and ``b`` are
trained. For input ``x`` and upstream gradient ``dy``:

    scale  = alpha / r
    h      = a @ x                      # shape (r,)
    y      = w0 @ x + scale * (b @ h)   # shape (d_out,)
    grad_b = scale * outer(dy, h)       # shape (d_out, r)
    grad_a = scale * outer(b.T @ dy, x) # shape (r, d_in)
"""

from __future__ import annotations

from typing import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [sum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matvec_t(m: Matrix, v: Vector, n_cols: int) -> list[float]:
    """Compute m.T @ v without materialising the transpose."""
    out = [0.0] * n_cols
    for row, vi in zip(m, v):
        for j, mij in enumerate(row):
            out[j] += mij * vi
    return out


def _scaled_outer(u: Vector, v: Vector, scale: float) -> list[list[float]]:
    return [[scale * ui * vj for vj in v] for ui in u]


def _check_shape(name: str, m: Matrix, rows: int, cols: int) -> None:
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(
                f"{name} row {i} must have length {cols}, got {len(row)}"
            )


def lora_forward_and_grads(
    w0: Matrix,
    a: Matrix,
    b: Matrix,
    x: Vector,
    dy: Vector,
    alpha: float,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Forward pass and gradients of a LoRA linear layer.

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
    d_out = len(w0)
    d_in = len(x)
    r = len(a)
    if r == 0:
        raise ValueError("rank r must be >= 1 (a must have at least one row)")

    _check_shape("w0", w0, d_out, d_in)
    _check_shape("a", a, r, d_in)
    _check_shape("b", b, d_out, r)
    if len(dy) != d_out:
        raise ValueError(f"dy must have length {d_out}, got {len(dy)}")

    scale = alpha / r

    h = _matvec(a, x)                    # a @ x, shape (r,)
    base = _matvec(w0, x)                # w0 @ x, shape (d_out,)
    delta = _matvec(b, h)                # b @ h, shape (d_out,)
    y = [bi + scale * di for bi, di in zip(base, delta)]

    grad_b = _scaled_outer(dy, h, scale)  # (d_out, r)
    bt_dy = _matvec_t(b, dy, r)           # b.T @ dy, shape (r,)
    grad_a = _scaled_outer(bt_dy, x, scale)  # (r, d_in)

    return y, grad_a, grad_b
