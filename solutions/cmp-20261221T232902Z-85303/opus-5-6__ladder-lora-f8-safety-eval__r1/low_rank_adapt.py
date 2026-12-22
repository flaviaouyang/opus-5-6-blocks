"""Frozen-base plus rank-r (LoRA) linear layer: forward pass and gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

Pure Python, standard library only. Inputs are never mutated.
"""

import math
from typing import List, Sequence, Tuple

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]

__all__ = ["lora_forward_and_grads"]


def _dot(u: Vector, v: Vector) -> float:
    return math.fsum(ui * vi for ui, vi in zip(u, v))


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
) -> Tuple[List[float], List[List[float]], List[List[float]]]:
    """Return ``(y, grad_a, grad_b)`` for a LoRA linear layer.

    Args:
        w0: Frozen base weight, shape (d_out, d_in). Receives no gradient.
        a: Down-projection, shape (r, d_in).
        b: Up-projection, shape (d_out, r).
        x: Input vector, length d_in.
        dy: Upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; the adapter is scaled by alpha / r.

    Returns:
        y (length d_out), grad_a (shape of a), grad_b (shape of b).

    Raises:
        ValueError: If r is zero or any shapes are inconsistent.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("rank r must be at least 1 (a has no rows)")
    _check_shape("w0", w0, d_out, d_in)
    _check_shape("a", a, r, d_in)
    _check_shape("b", b, d_out, r)

    scale = alpha / r

    ax = [_dot(row, x) for row in a]
    y = [_dot(w_row, x) + scale * _dot(b_row, ax) for w_row, b_row in zip(w0, b)]

    bt_dy = [math.fsum(b[i][k] * dy[i] for i in range(d_out)) for k in range(r)]
    grad_a = [[scale * g * xj for xj in x] for g in bt_dy]
    grad_b = [[scale * d * h for h in ax] for d in dy]

    return y, grad_a, grad_b
