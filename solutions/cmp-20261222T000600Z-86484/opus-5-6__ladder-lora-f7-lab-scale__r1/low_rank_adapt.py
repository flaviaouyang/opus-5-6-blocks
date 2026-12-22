"""Frozen-base plus rank-r (LoRA) linear layer: forward pass and gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

``w0`` is frozen, so no gradient is computed for it. Matrices are row-major
sequences of rows. Pure Python, standard library only.
"""

import math
from collections.abc import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]

__all__ = ["lora_forward_and_grads"]


def _dot(u: Vector, v: Vector) -> float:
    return math.fsum(ui * vi for ui, vi in zip(u, v, strict=True))


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [_dot(row, v) for row in m]


def _scaled_outer(scale: float, u: Vector, v: Vector) -> list[list[float]]:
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
    """Return ``(y, grad_a, grad_b)`` for a single input vector.

    Args:
        w0: Frozen base weight, shape ``(d_out, d_in)``.
        a: Down-projection, shape ``(r, d_in)``.
        b: Up-projection, shape ``(d_out, r)``.
        x: Input, length ``d_in``.
        dy: Upstream gradient dL/dy, length ``d_out``.
        alpha: Adapter scaling numerator; the adapter is scaled by ``alpha / r``.

    Returns:
        ``y`` of length ``d_out``, ``grad_a`` with the shape of ``a``, and
        ``grad_b`` with the shape of ``b``.

    Raises:
        ValueError: If the rank is zero or any shapes are inconsistent.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("a must have at least one row (rank r >= 1)")
    _check_shape("w0", w0, d_out, d_in)
    _check_shape("a", a, r, d_in)
    _check_shape("b", b, d_out, r)

    scale = alpha / r

    ax = _matvec(a, x)
    y = [_dot(w_row, x) + scale * _dot(b_row, ax) for w_row, b_row in zip(w0, b)]

    bt_dy = [_dot([b_row[k] for b_row in b], dy) for k in range(r)]
    grad_a = _scaled_outer(scale, bt_dy, x)
    grad_b = _scaled_outer(scale, dy, ax)

    return y, grad_a, grad_b
