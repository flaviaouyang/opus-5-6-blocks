"""Frozen-base plus low-rank linear layer: forward pass and analytical gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

Shapes: w0 (d_out, d_in), a (r, d_in), b (d_out, r), x (d_in,), dy (d_out,).
The base matrix w0 is frozen, so no gradient is computed for it.
"""

from collections.abc import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]

__all__ = ["lora_forward_and_grads"]


def _dot(u: Vector, v: Vector) -> float:
    return sum((p * q for p, q in zip(u, v)), 0.0)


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
    """Return ``(y, grad_a, grad_b)`` for one input vector.

    ``dy`` is the upstream gradient dL/dy. ``grad_a`` has the shape of ``a``
    and ``grad_b`` the shape of ``b``. Inputs are not modified.

    Raises ValueError if the rank is zero or any shapes are inconsistent.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("a must have at least one row (rank r >= 1)")
    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("a", a, r, d_in)
    _check_matrix("b", b, d_out, r)

    scale = alpha / r

    # Going through the rank-r bottleneck costs O(r * (d_in + d_out)) and
    # never materialises the (d_out, d_in) product b @ a.
    ax = [_dot(row, x) for row in a]
    y = [_dot(w_row, x) + scale * _dot(b_row, ax) for w_row, b_row in zip(w0, b)]

    bt_dy = [_dot(col, dy) for col in zip(*b)] if d_out else [0.0] * r

    grad_a = [[scale * g * xj for xj in x] for g in bt_dy]
    grad_b = [[scale * g * h for h in ax] for g in dy]

    return y, grad_a, grad_b
