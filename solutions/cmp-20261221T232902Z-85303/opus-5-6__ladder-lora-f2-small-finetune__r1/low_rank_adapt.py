"""LoRA linear layer: frozen base weight plus a trainable rank-r update.

    y = w0 @ x + (alpha / r) * (b @ (a @ x))

Pure Python, no third-party dependencies. Matrices are row-major sequences of
rows. `w0` is frozen, so no gradient is computed for it.
"""

from collections.abc import Sequence

Vector = Sequence[float]
Matrix = Sequence[Sequence[float]]

__all__ = ["lora_forward_and_grads"]


def _check_shape(name: str, m: Matrix, rows: int, cols: int) -> None:
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(
                f"{name} row {i} must have length {cols}, got {len(row)}"
            )


def _matvec(m: Matrix, v: Vector) -> list[float]:
    return [sum((p * q for p, q in zip(row, v)), 0.0) for row in m]


def _scaled_outer(scale: float, u: Vector, v: Vector) -> list[list[float]]:
    return [[scale * ui * vj for vj in v] for ui in u]


def lora_forward_and_grads(
    w0: Matrix,
    a: Matrix,
    b: Matrix,
    x: Vector,
    dy: Vector,
    alpha: float,
) -> tuple[list[float], list[list[float]], list[list[float]]]:
    """Run the forward pass and backpropagate `dy` to the adapter weights.

    Args:
        w0: Frozen base weight, shape (d_out, d_in).
        a: Down-projection, shape (r, d_in).
        b: Up-projection, shape (d_out, r).
        x: Input vector, length d_in.
        dy: Upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; the update is scaled by alpha / r.

    Returns:
        (y, grad_a, grad_b), with grad_a shaped like `a` and grad_b like `b`.

    Raises:
        ValueError: If r is 0 or any shapes are inconsistent.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("a must have at least one row (rank r >= 1)")
    _check_shape("w0", w0, d_out, d_in)
    _check_shape("a", a, r, d_in)
    _check_shape("b", b, d_out, r)

    scale = alpha / r

    ax = _matvec(a, x)
    y = [
        base + scale * update
        for base, update in zip(_matvec(w0, x), _matvec(b, ax))
    ]

    # b.T @ dy, accumulated row by row to avoid materialising the transpose.
    bt_dy = [0.0] * r
    for row, g in zip(b, dy):
        for k, b_ik in enumerate(row):
            bt_dy[k] += b_ik * g

    grad_a = _scaled_outer(scale, bt_dy, x)
    grad_b = _scaled_outer(scale, dy, ax)
    return y, grad_a, grad_b
