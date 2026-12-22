"""LoRA linear layer: forward pass and analytical adapter gradients (pure Python).

    scale  = alpha / r
    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)        # shape (d_out, r)
    grad_a = scale * outer(b.T @ dy, x)      # shape (r, d_in)

``w0`` is frozen, so no gradient is computed for it.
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
            raise ValueError(f"{name}[{i}] must have length {cols}, got {len(row)}")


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
    """Run the LoRA forward pass and backpropagate ``dy`` to ``a`` and ``b``.

    Args:
        w0: Frozen base weight, shape (d_out, d_in).
        a: Down-projection, shape (r, d_in).
        b: Up-projection, shape (d_out, r).
        x: Input vector, length d_in.
        dy: Upstream gradient dL/dy, length d_out.
        alpha: LoRA scaling numerator; the adapter is scaled by alpha / r.

    Returns:
        ``(y, grad_a, grad_b)`` with shapes (d_out,), (r, d_in), (d_out, r).

    Raises:
        ValueError: If r is zero or any shapes are inconsistent.
    """
    d_in, d_out, r = len(x), len(dy), len(a)
    if r == 0:
        raise ValueError("a must have at least one row (rank r >= 1)")
    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("a", a, r, d_in)
    _check_matrix("b", b, d_out, r)

    scale = alpha / r

    ax = _matvec(a, x)
    y = [base + scale * delta for base, delta in zip(_matvec(w0, x), _matvec(b, ax))]

    # b.T @ dy, computed without materialising the transpose.
    bt_dy = [_dot([row[k] for row in b], dy) for k in range(r)]

    grad_a = _scaled_outer(scale, bt_dy, x)
    grad_b = _scaled_outer(scale, dy, ax)
    return y, grad_a, grad_b
