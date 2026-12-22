"""LoRA linear layer: frozen base weight plus a trainable rank-r update.

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

Shapes: w0 (d_out, d_in), a (r, d_in), b (d_out, r), x (d_in,), dy (d_out,).
`w0` is frozen, so no gradient is computed for it. The low-rank path is never
materialised as a (d_out, d_in) matrix; its cost is O(r * (d_in + d_out)).
"""

from collections.abc import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]

__all__ = ["lora_forward_and_grads"]


def _check_matrix(name: str, m: Matrix, rows: int, cols: int) -> None:
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(
                f"{name}[{i}] must have length {cols}, got {len(row)}"
            )


def _dot(u: Vector, v: Vector) -> float:
    return sum((p * q for p, q in zip(u, v)), 0.0)


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [_dot(row, v) for row in m]


def _scaled_outer(scale: float, u: Vector, v: Vector) -> list[list[float]]:
    return [[scale * p * q for q in v] for p in u]


def lora_forward_and_grads(
    w0: Matrix,
    a: Matrix,
    b: Matrix,
    x: Vector,
    dy: Vector,
    alpha: float,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Run the LoRA forward pass and backpropagate `dy` to `a` and `b`.

    `dy` is dL/dy for the scalar loss L. Returns `(y, grad_a, grad_b)`, where
    `grad_a` has the shape of `a` and `grad_b` the shape of `b`. Inputs are not
    modified. Raises ValueError on an empty dimension or a shape mismatch.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if d_in == 0 or d_out == 0 or r == 0:
        raise ValueError(
            f"dimensions must be positive, got d_in={d_in}, d_out={d_out}, r={r}"
        )
    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("a", a, r, d_in)
    _check_matrix("b", b, d_out, r)

    scale = alpha / r

    ax = _matvec(a, x)
    y = [
        base + scale * delta
        for base, delta in zip(_matvec(w0, x), _matvec(b, ax))
    ]

    bt_dy = [_dot(col, dy) for col in zip(*b)]
    grad_a = _scaled_outer(scale, bt_dy, x)
    grad_b = _scaled_outer(scale, dy, ax)

    return y, grad_a, grad_b
