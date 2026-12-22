"""Frozen-base plus rank-r linear layer: forward pass and analytical gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

`w0` is frozen, so no gradient is computed for it. Matrices are row-major
sequences of rows. Inputs are never modified.
"""

from collections.abc import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


def _dot(u: Vector, v: Vector) -> float:
    return sum((p * q for p, q in zip(u, v)), 0.0)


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

    Shapes: w0 (d_out, d_in), a (r, d_in), b (d_out, r), x (d_in,),
    dy (d_out,) where dy is dL/dy. grad_a and grad_b match a and b.

    Raises ValueError if r is 0 or any shape is inconsistent.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("rank r must be at least 1 (a has no rows)")
    _check_shape("w0", w0, d_out, d_in)
    _check_shape("a", a, r, d_in)
    _check_shape("b", b, d_out, r)

    scale = alpha / r

    # Project through the rank-r bottleneck; never form the d_out x d_in b @ a.
    ax = [_dot(row, x) for row in a]
    y = [_dot(w_row, x) + scale * _dot(b_row, ax) for w_row, b_row in zip(w0, b)]

    # b.T @ dy: zip(*b) iterates over the columns of b. If d_out == 0 it would
    # yield nothing, so index by rank to keep grad_a's shape correct.
    bt_dy = [_dot([b_row[k] for b_row in b], dy) for k in range(r)]

    grad_a = [[scale * g * xj for xj in x] for g in bt_dy]
    grad_b = [[scale * g * h for h in ax] for g in dy]
    return y, grad_a, grad_b
