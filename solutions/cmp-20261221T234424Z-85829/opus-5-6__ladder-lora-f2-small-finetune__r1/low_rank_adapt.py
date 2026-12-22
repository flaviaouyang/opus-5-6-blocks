"""LoRA linear layer: frozen base weight plus a trainable rank-r update.

Forward:    y = w0 @ x + scale * (b @ (a @ x)),   scale = alpha / r

Backward, given dy = dL/dy:
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)

w0 is frozen, so no gradient is computed for it. Matrices are row-major lists
of rows. Pure Python, standard library only.
"""

from collections.abc import Sequence
from operator import mul

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]

__all__ = ["lora_forward_and_grads"]


def _check_shape(name: str, m: Matrix, rows: int, cols: int) -> None:
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(
                f"{name}[{i}] must have length {cols}, got {len(row)}"
            )


def _dot(u: Vector, v: Vector) -> float:
    return sum(map(mul, u, v))


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [_dot(row, v) for row in m]


def _scaled_outer(scale: float, u: Vector, v: Vector) -> list[list[float]]:
    return [[su * vj for vj in v] for su in (scale * ui for ui in u)]


def lora_forward_and_grads(
    w0: Matrix,
    a: Matrix,
    b: Matrix,
    x: Vector,
    dy: Vector,
    alpha: float,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Run the LoRA forward pass and compute gradients for a and b.

    Args:
        w0: Frozen base weight, shape (d_out, d_in).
        a: Down-projection, shape (r, d_in).
        b: Up-projection, shape (d_out, r).
        x: Input vector, length d_in.
        dy: Upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; the update is scaled by alpha / r.

    Returns:
        (y, grad_a, grad_b), with y of length d_out and the gradients shaped
        like a and b respectively. Inputs are not modified.

    Raises:
        ValueError: If r is zero or any shapes are inconsistent.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("a must have at least one row (rank r >= 1)")
    _check_shape("w0", w0, d_out, d_in)
    _check_shape("a", a, r, d_in)
    _check_shape("b", b, d_out, r)

    scale = alpha / r

    # Project down to rank r first: O(r * (d_in + d_out)), never forming b @ a.
    ax = _matvec(a, x)
    y = [
        base + scale * delta
        for base, delta in zip(_matvec(w0, x), _matvec(b, ax))
    ]

    bt_dy = [_dot(col, dy) for col in zip(*b)] if d_out else [0.0] * r

    grad_a = _scaled_outer(scale, bt_dy, x)
    grad_b = _scaled_outer(scale, dy, ax)
    return y, grad_a, grad_b
