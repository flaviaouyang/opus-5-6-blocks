"""Frozen-base plus rank-r (LoRA) linear layer: forward pass and gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_a = scale * outer(b.T @ dy, x)
    grad_b = scale * outer(dy, a @ x)

``w0`` is frozen, so no gradient is computed for it. Matrices are row-major
sequences of rows. Requires Python 3.12+ (``math.sumprod``).
"""

import math
from collections.abc import Sequence

__all__ = ["lora_forward_and_grads"]

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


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
        alpha: LoRA scaling numerator; the adapter is scaled by ``alpha / r``.

    Returns:
        ``y`` of length ``d_out``, ``grad_a`` shaped like ``a`` and ``grad_b``
        shaped like ``b``. The inputs are not modified.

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

    # Going through the rank-r bottleneck costs O(r * (d_in + d_out)); b @ a is
    # never materialised.
    ax = [math.sumprod(row, x) for row in a]
    y = [
        math.sumprod(w_row, x) + scale * math.sumprod(b_row, ax)
        for w_row, b_row in zip(w0, b)
    ]

    # b.T @ dy, accumulated row by row to keep b's row-major access order.
    bt_dy = [0.0] * r
    for b_row, g in zip(b, dy):
        for k, b_ik in enumerate(b_row):
            bt_dy[k] += b_ik * g

    grad_a = [[c * x_j for x_j in x] for c in (scale * v for v in bt_dy)]
    grad_b = [[c * h for h in ax] for c in (scale * g for g in dy)]
    return y, grad_a, grad_b
