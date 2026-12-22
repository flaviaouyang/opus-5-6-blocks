"""Frozen-base plus rank-r (LoRA) linear layer: forward pass and gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

Shapes: w0 (d_out, d_in), a (r, d_in), b (d_out, r), x (d_in,), dy (d_out,).
`w0` is frozen, so no gradient is computed for it. Inputs are never mutated.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]

__all__ = ["lora_forward_and_grads"]


def _dot(u: Vector, v: Vector) -> float:
    # fsum keeps the result independent of summation order.
    return math.fsum(ui * vi for ui, vi in zip(u, v))


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [_dot(row, v) for row in m]


def _matvec_t(m: Matrix, v: Vector) -> list[float]:
    """Compute m.T @ v."""
    return [_dot(col, v) for col in zip(*m)]


def _scaled_outer(scale: float, u: Vector, v: Vector) -> list[list[float]]:
    return [[scale * ui * vj for vj in v] for ui in u]


def _check_shape(name: str, m: Matrix, rows: int, cols: int) -> None:
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(
                f"{name} must have {cols} columns, got {len(row)} in row {i}"
            )


def lora_forward_and_grads(
    w0: Matrix,
    a: Matrix,
    b: Matrix,
    x: Vector,
    dy: Vector,
    alpha: float,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Run the LoRA linear layer and backpropagate `dy` to `a` and `b`.

    Args:
        w0: Frozen base weight, shape (d_out, d_in).
        a: Down-projection, shape (r, d_in).
        b: Up-projection, shape (d_out, r).
        x: Input vector, length d_in.
        dy: Upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; the adapter is scaled by alpha / r.

    Returns:
        (y, grad_a, grad_b), where the gradients match the shapes of a and b.

    Raises:
        ValueError: If any dimension is zero or the shapes are inconsistent.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if not (d_in and d_out and r):
        raise ValueError(
            f"dimensions must be nonzero, got d_in={d_in}, d_out={d_out}, r={r}"
        )
    _check_shape("w0", w0, d_out, d_in)
    _check_shape("a", a, r, d_in)
    _check_shape("b", b, d_out, r)

    scale = alpha / r
    ax = _matvec(a, x)

    y = [
        base + scale * delta
        for base, delta in zip(_matvec(w0, x), _matvec(b, ax))
    ]
    grad_a = _scaled_outer(scale, _matvec_t(b, dy), x)
    grad_b = _scaled_outer(scale, dy, ax)
    return y, grad_a, grad_b
