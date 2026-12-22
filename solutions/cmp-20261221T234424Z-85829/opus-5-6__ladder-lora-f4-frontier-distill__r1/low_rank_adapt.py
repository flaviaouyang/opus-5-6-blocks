"""Frozen-base plus low-rank (LoRA) linear layer: forward pass and gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

`w0` is frozen, so no gradient is produced for it. Pure standard library.
"""

import math

Vector = list[float]
Matrix = list[list[float]]


def _dot(u: Vector, v: Vector) -> float:
    return math.fsum(ui * vi for ui, vi in zip(u, v))


def _matvec(m: Matrix, v: Vector) -> Vector:
    return [_dot(row, v) for row in m]


def _scaled_outer(scale: float, u: Vector, v: Vector) -> Matrix:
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
) -> tuple[Vector, Matrix, Matrix]:
    """Return `(y, grad_a, grad_b)` for a single input vector.

    Args:
        w0: Frozen base weight, shape (d_out, d_in).
        a: Down-projection, shape (r, d_in).
        b: Up-projection, shape (d_out, r).
        x: Input, length d_in.
        dy: Upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; the adapter is scaled by alpha / r.

    Raises:
        ValueError: If r is zero or any shapes are inconsistent.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("rank r must be at least 1")
    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("a", a, r, d_in)
    _check_matrix("b", b, d_out, r)

    scale = alpha / r
    ax = _matvec(a, x)
    y = [base + scale * delta for base, delta in zip(_matvec(w0, x), _matvec(b, ax))]

    bt_dy = [math.fsum(b[i][k] * dy[i] for i in range(d_out)) for k in range(r)]
    grad_a = _scaled_outer(scale, bt_dy, x)
    grad_b = _scaled_outer(scale, dy, ax)
    return y, grad_a, grad_b
