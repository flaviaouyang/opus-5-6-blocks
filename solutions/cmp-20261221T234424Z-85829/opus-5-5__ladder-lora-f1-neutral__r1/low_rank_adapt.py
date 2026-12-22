"""Low-rank incremental drift calibration of a linear sensor projection matrix.

Frozen base weight ``w0`` plus a rank-``r`` update ``scale * b @ a`` with
``scale = alpha / r``. Pure Python (stdlib + math only).
"""

import math

__all__ = ["lora_forward_and_grads"]


def _check_matrix(name, m, rows, cols):
    if len(m) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(m)}")
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(
                f"{name} row {i} must have length {cols}, got {len(row)}"
            )


def _matvec(m, v):
    return [math.fsum(mij * vj for mij, vj in zip(row, v)) for row in m]


def lora_forward_and_grads(w0, a, b, x, dy, alpha):
    """Forward pass and gradients w.r.t. ``a`` and ``b``.

    Args:
        w0: frozen base matrix, shape (d_out, d_in).
        a: down-projection, shape (r, d_in).
        b: up-projection, shape (d_out, r).
        x: input vector, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: scalar scaling factor; effective scale is alpha / r.

    Returns:
        (y, grad_a, grad_b) where
          y      = w0 @ x + scale * b @ (a @ x)          (length d_out)
          grad_a = scale * outer(b.T @ dy, x)            (r x d_in)
          grad_b = scale * outer(dy, a @ x)              (d_out x r)
    """
    d_out = len(w0)
    d_in = len(x)
    r = len(a)
    if r == 0:
        raise ValueError("rank r must be >= 1 (a has no rows)")
    if d_out == 0:
        raise ValueError("w0 must have at least one row")
    _check_matrix("w0", w0, d_out, d_in)
    _check_matrix("a", a, r, d_in)
    _check_matrix("b", b, d_out, r)
    if len(dy) != d_out:
        raise ValueError(f"dy must have length {d_out}, got {len(dy)}")

    scale = float(alpha) / r

    # Forward
    ax = _matvec(a, x)                      # (r,)
    base = _matvec(w0, x)                   # (d_out,)
    delta = _matvec(b, ax)                  # (d_out,)
    y = [base[i] + scale * delta[i] for i in range(d_out)]

    # Backward
    # b.T @ dy -> (r,)
    bt_dy = [math.fsum(b[i][k] * dy[i] for i in range(d_out)) for k in range(r)]
    grad_a = [[scale * bt_dy[k] * xj for xj in x] for k in range(r)]
    grad_b = [[scale * dy[i] * ax[k] for k in range(r)] for i in range(d_out)]

    return y, grad_a, grad_b
