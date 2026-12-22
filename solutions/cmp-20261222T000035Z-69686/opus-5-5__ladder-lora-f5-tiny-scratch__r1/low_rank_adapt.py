"""Low-rank adapter (LoRA-style) linear layer: forward pass and analytical gradients.

Pure Python (stdlib + math only). Matrices are lists of rows (list[list[float]]),
vectors are list[float].

Given a frozen base weight w0 (d_out, d_in) and trainable factors
a (r, d_in) and b (d_out, r):

    scale  = alpha / r
    h      = a @ x                          # (r,)
    y      = w0 @ x + scale * (b @ h)       # (d_out,)
    grad_b = scale * outer(dy, h)           # (d_out, r)
    grad_a = scale * outer(b.T @ dy, x)     # (r, d_in)
"""

from __future__ import annotations

import math

Vector = list[float]
Matrix = list[list[float]]


def _shape(m: Matrix, name: str) -> tuple[int, int]:
    rows = len(m)
    if rows == 0:
        raise ValueError(f"{name} must have at least one row")
    cols = len(m[0])
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(
                f"{name} is ragged: row 0 has {cols} columns, row {i} has {len(row)}"
            )
    return rows, cols


def _matvec(m: Matrix, v: Vector) -> Vector:
    return [math.fsum(mij * vj for mij, vj in zip(row, v)) for row in m]


def _matTvec(m: Matrix, v: Vector) -> Vector:
    """Compute m.T @ v without materializing the transpose."""
    cols = len(m[0])
    return [math.fsum(m[i][j] * v[i] for i in range(len(m))) for j in range(cols)]


def _scaled_outer(s: float, u: Vector, v: Vector) -> Matrix:
    return [[s * ui * vj for vj in v] for ui in u]


def lora_forward_and_grads(
    w0: Matrix,
    a: Matrix,
    b: Matrix,
    x: Vector,
    dy: Vector,
    alpha: float,
) -> tuple[Vector, Matrix, Matrix]:
    """Forward pass and gradients w.r.t. the low-rank factors.

    Args:
        w0: frozen base weight, shape (d_out, d_in).
        a: down-projection, shape (r, d_in).
        b: up-projection, shape (d_out, r).
        x: input vector, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: scaling numerator; effective scale is alpha / r.

    Returns:
        (y, grad_a, grad_b) with shapes (d_out,), (r, d_in), (d_out, r).
    """
    d_out, d_in = _shape(w0, "w0")
    r, a_cols = _shape(a, "a")
    b_rows, b_cols = _shape(b, "b")

    if a_cols != d_in:
        raise ValueError(f"a has {a_cols} columns, expected d_in={d_in}")
    if b_rows != d_out or b_cols != r:
        raise ValueError(f"b has shape ({b_rows}, {b_cols}), expected ({d_out}, {r})")
    if len(x) != d_in:
        raise ValueError(f"x has length {len(x)}, expected d_in={d_in}")
    if len(dy) != d_out:
        raise ValueError(f"dy has length {len(dy)}, expected d_out={d_out}")

    scale = alpha / r

    h = _matvec(a, x)          # (r,)
    base = _matvec(w0, x)      # (d_out,)
    delta = _matvec(b, h)      # (d_out,)
    y = [bi + scale * di for bi, di in zip(base, delta)]

    grad_b = _scaled_outer(scale, dy, h)   # (d_out, r)
    g = _matTvec(b, dy)                    # (r,)  = b.T @ dy
    grad_a = _scaled_outer(scale, g, x)    # (r, d_in)

    return y, grad_a, grad_b


if __name__ == "__main__":
    # Self-check against central finite differences on L = dot(dy, y).
    import random

    rng = random.Random(0)
    d_in, d_out, r, alpha = 5, 4, 2, 8.0

    def rand(rows: int, cols: int) -> Matrix:
        return [[rng.uniform(-1, 1) for _ in range(cols)] for _ in range(rows)]

    w0, a, b = rand(d_out, d_in), rand(r, d_in), rand(d_out, r)
    x = [rng.uniform(-1, 1) for _ in range(d_in)]
    dy = [rng.uniform(-1, 1) for _ in range(d_out)]

    y, ga, gb = lora_forward_and_grads(w0, a, b, x, dy, alpha)

    def loss(a_: Matrix, b_: Matrix) -> float:
        y_, _, _ = lora_forward_and_grads(w0, a_, b_, x, dy, alpha)
        return math.fsum(u * v for u, v in zip(dy, y_))

    eps, max_err = 1e-6, 0.0
    for m, g in ((a, ga), (b, gb)):
        for i in range(len(m)):
            for j in range(len(m[0])):
                orig = m[i][j]
                m[i][j] = orig + eps
                lp = loss(a, b)
                m[i][j] = orig - eps
                lm = loss(a, b)
                m[i][j] = orig
                max_err = max(max_err, abs((lp - lm) / (2 * eps) - g[i][j]))

    print(f"max |analytic - numeric| = {max_err:.3e}")
    assert max_err < 1e-6, "gradient check failed"
    print("gradient check passed")
