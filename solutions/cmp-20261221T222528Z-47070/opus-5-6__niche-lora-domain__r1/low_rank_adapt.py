"""LoRA linear layer: frozen base weight plus a trainable rank-r update.

Forward:
    scale = alpha / r
    y     = w0 @ x + scale * (b @ (a @ x))

Gradients, given the upstream gradient dy = dL/dy (w0 is frozen, so it has none):
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

Shapes: w0 (d_out, d_in), a (r, d_in), b (d_out, r), x (d_in,), dy (d_out,).
"""

from collections.abc import Sequence
from operator import mul

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]

__all__ = ["lora_forward_and_grads"]


def _dot(u: Vector, v: Vector) -> float:
    return sum(map(mul, u, v), 0.0)


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [_dot(row, v) for row in m]


def _scaled_outer(scale: float, u: Vector, v: Vector) -> list[list[float]]:
    return [[scale * ui * vj for vj in v] for ui in u]


def _check_matrix(name: str, m: Matrix, rows: int, cols: int) -> None:
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(f"{name}[{i}] must have length {cols}, got {len(row)}")


def lora_forward_and_grads(
    w0: Matrix,
    a: Matrix,
    b: Matrix,
    x: Vector,
    dy: Vector,
    alpha: float,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Return ``(y, grad_a, grad_b)`` for a single input vector.

    ``grad_a`` has the shape of ``a`` and ``grad_b`` the shape of ``b``. Inputs
    are not modified. Raises ``ValueError`` if the rank is zero or any shapes
    disagree.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("a must have at least one row (rank r >= 1)")
    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("a", a, r, d_in)
    _check_matrix("b", b, d_out, r)

    scale = alpha / r

    # Going through the rank-r bottleneck avoids ever forming b @ a.
    ax = _matvec(a, x)
    y = [base + scale * _dot(b_row, ax) for base, b_row in zip(_matvec(w0, x), b)]

    bt_dy = [_dot(b_col, dy) for b_col in zip(*b)] if d_out else [0.0] * r

    grad_a = _scaled_outer(scale, bt_dy, x)
    grad_b = _scaled_outer(scale, dy, ax)
    return y, grad_a, grad_b
