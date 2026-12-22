"""Frozen-base plus rank-r linear layer: forward pass and analytical gradients.

    y = w0 @ x + scale * (b @ (a @ x)),    scale = alpha / r

``w0`` (d_out x d_in) is frozen; only ``a`` (r x d_in) and ``b`` (d_out x r)
receive gradients. The product ``b @ a`` is never formed, so the low-rank part
costs O(r * (d_in + d_out)) for the forward pass and for the gradients.
"""

from typing import List, Sequence, Tuple

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


def _check_shape(name: str, m: Matrix, rows: int, cols: int) -> None:
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(
                f"{name}[{i}] must have length {cols}, got {len(row)}"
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
) -> Tuple[List[float], List[List[float]], List[List[float]]]:
    """Return ``(y, grad_a, grad_b)`` for one input vector.

    Args:
        w0: frozen base matrix, shape (d_out, d_in).
        a: down-projection, shape (r, d_in).
        b: up-projection, shape (d_out, r).
        x: input, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: scaling numerator; the low-rank term is scaled by alpha / r.

    Returns:
        y: output, length d_out.
        grad_a: scale * outer(b.T @ dy, x), shape (r, d_in).
        grad_b: scale * outer(dy, a @ x), shape (d_out, r).

    Raises:
        ValueError: if the rank is zero or any shapes are inconsistent.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("rank must be at least 1 (a has no rows)")
    _check_shape("w0", w0, d_out, d_in)
    _check_shape("a", a, r, d_in)
    _check_shape("b", b, d_out, r)

    scale = alpha / r

    ax = [_dot(row, x) for row in a]
    y = [_dot(w_row, x) + scale * _dot(b_row, ax) for w_row, b_row in zip(w0, b)]

    bt_dy = [_dot([b_row[k] for b_row in b], dy) for k in range(r)]
    grad_a = [[scale * g * xj for xj in x] for g in bt_dy]
    grad_b = [[scale * d * h for h in ax] for d in dy]

    return y, grad_a, grad_b
