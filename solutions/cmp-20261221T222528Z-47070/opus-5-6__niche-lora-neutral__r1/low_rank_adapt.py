"""Frozen-base plus rank-r linear layer: forward pass and analytical gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

``w0`` is frozen, so no gradient is computed for it. The product ``b @ a`` is
never formed: the low-rank path costs O(r * (d_in + d_out)).
"""

from collections.abc import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


def _check_matrix(name: str, m: Matrix, rows: int, cols: int) -> None:
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(
                f"{name} row {i} must have length {cols}, got {len(row)}"
            )


def _dot(u: Vector, v: Vector) -> float:
    return sum((p * q for p, q in zip(u, v)), 0.0)


def lora_forward_and_grads(
    w0: Matrix,
    a: Matrix,
    b: Matrix,
    x: Vector,
    dy: Vector,
    alpha: float,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Return ``(y, grad_a, grad_b)`` for one input vector.

    Shapes: ``w0`` (d_out, d_in), ``a`` (r, d_in), ``b`` (d_out, r),
    ``x`` (d_in,), ``dy`` (d_out,) where ``dy`` is dL/dy. ``grad_a`` and
    ``grad_b`` have the shapes of ``a`` and ``b``. Inputs are not modified.

    Raises ValueError if the rank is zero or any shapes are inconsistent.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("a must have at least one row (rank r >= 1)")
    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("a", a, r, d_in)
    _check_matrix("b", b, d_out, r)

    scale = alpha / r

    ax = [_dot(row, x) for row in a]
    y = [_dot(w_row, x) + scale * _dot(b_row, ax) for w_row, b_row in zip(w0, b)]

    # b.T @ dy, accumulated row by row over b.
    bt_dy = [0.0] * r
    for b_row, g in zip(b, dy):
        for k, b_ik in enumerate(b_row):
            bt_dy[k] += b_ik * g

    grad_a = [[scale * g * x_j for x_j in x] for g in bt_dy]
    grad_b = [[scale * g * h for h in ax] for g in dy]
    return y, grad_a, grad_b
