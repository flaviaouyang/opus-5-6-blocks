"""Frozen-base plus rank-r linear layer: forward pass and analytical gradients.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

`w0` is frozen, so no gradient is computed for it. Pure standard library.
"""

from collections.abc import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]


def _check_matrix(name: str, m: Matrix, rows: int, cols: int) -> None:
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(f"{name}[{i}] must have length {cols}, got {len(row)}")


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [sum((p * q for p, q in zip(row, v)), 0.0) for row in m]


def _scaled_outer(scale: float, u: Vector, v: Vector) -> list[list[float]]:
    return [[scale * ui * vj for vj in v] for ui in u]


def lora_forward_and_grads(
    w0: Matrix, a: Matrix, b: Matrix, x: Vector, dy: Vector, alpha: float
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Return `(y, grad_a, grad_b)` for a single input vector.

    Shapes: w0 (d_out, d_in), a (r, d_in), b (d_out, r), x (d_in,), dy (d_out,).
    `dy` is the upstream gradient dL/dy. `grad_a` and `grad_b` have the shapes
    of `a` and `b`. Inputs are not modified. Raises ValueError if shapes
    disagree or r is 0.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("rank r must be at least 1")
    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("a", a, r, d_in)
    _check_matrix("b", b, d_out, r)

    scale = alpha / r

    # Going through the rank-r bottleneck costs O(r * (d_in + d_out)); the
    # d_out x d_in product b @ a is never formed.
    ax = _matvec(a, x)
    base = _matvec(w0, x)
    delta = _matvec(b, ax)
    y = [p + scale * q for p, q in zip(base, delta)]

    bt_dy = [sum((b[i][k] * dy[i] for i in range(d_out)), 0.0) for k in range(r)]
    grad_a = _scaled_outer(scale, bt_dy, x)
    grad_b = _scaled_outer(scale, dy, ax)

    return y, grad_a, grad_b
