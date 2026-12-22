"""LoRA linear layer: frozen base weight plus a trainable rank-r update.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

Shapes: w0 (d_out, d_in), a (r, d_in), b (d_out, r), x (d_in,), dy (d_out,).
The low-rank path is never expanded into a (d_out, d_in) matrix, so it costs
O(r * (d_in + d_out)) on top of the base product. `w0` is frozen and gets no
gradient.
"""

from collections.abc import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]

__all__ = ["lora_forward_and_grads"]


def _dot(u: Vector, v: Vector) -> float:
    return sum(ui * vi for ui, vi in zip(u, v))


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

    `dy` is the upstream gradient dL/dy. `grad_a` and `grad_b` have the shapes
    of `a` and `b`. Inputs are not modified. Raises ValueError if the rank is
    zero or any shapes disagree.
    """
    r, d_in, d_out = len(a), len(x), len(dy)
    if r == 0:
        raise ValueError("a must have at least one row (rank r >= 1)")
    _check_shape("w0", w0, d_out, d_in)
    _check_shape("a", a, r, d_in)
    _check_shape("b", b, d_out, r)

    scale = alpha / r
    ax = _matvec(a, x)

    y = [
        _dot(w_row, x) + scale * _dot(b_row, ax)
        for w_row, b_row in zip(w0, b)
    ]

    # b.T @ dy, without materialising the transpose.
    bt_dy = [sum(b_row[k] * g for b_row, g in zip(b, dy)) for k in range(r)]

    grad_a = _scaled_outer(scale, bt_dy, x)
    grad_b = _scaled_outer(scale, dy, ax)
    return y, grad_a, grad_b
