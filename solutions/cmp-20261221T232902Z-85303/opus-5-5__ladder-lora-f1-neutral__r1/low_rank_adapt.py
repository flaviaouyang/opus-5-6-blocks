"""Low-rank incremental drift calibration of a linear sensor projection matrix.

Frozen base weight ``w0`` plus a rank-``r`` update ``scale * b @ a`` where
``scale = alpha / r``. Pure Python (stdlib + math only).

    y      = w0 @ x + scale * (b @ (a @ x))
    grad_b = scale * outer(dy, a @ x)
    grad_a = scale * outer(b.T @ dy, x)
"""

import math

__all__ = ["lora_forward_and_grads"]


def _shape(m, name):
    rows = len(m)
    if rows == 0:
        return 0, None
    cols = len(m[0])
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(f"{name} is ragged: row {i} has length {len(row)}, expected {cols}")
    return rows, cols


def _matvec(m, v):
    return [math.fsum(mij * vj for mij, vj in zip(row, v)) for row in m]


def lora_forward_and_grads(w0, a, b, x, dy, alpha):
    """Forward pass and gradients w.r.t. ``a`` and ``b`` of a frozen-base + rank-r layer.

    Args:
        w0: frozen base matrix, shape (d_out, d_in).
        a: down-projection, shape (r, d_in).
        b: up-projection, shape (d_out, r).
        x: input vector, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: scalar scaling numerator; effective scale is alpha / r.

    Returns:
        (y, grad_a, grad_b) with y of length d_out, grad_a of shape (r, d_in),
        grad_b of shape (d_out, r).
    """
    x = [float(v) for v in x]
    dy = [float(v) for v in dy]
    d_in = len(x)
    d_out = len(dy)

    r, a_cols = _shape(a, "a")
    if r == 0:
        raise ValueError("rank r must be >= 1 (a has no rows)")
    if a_cols != d_in:
        raise ValueError(f"a must have shape (r, {d_in}); got ({r}, {a_cols})")

    w_rows, w_cols = _shape(w0, "w0")
    if w_rows != d_out or (d_out > 0 and w_cols != d_in):
        raise ValueError(f"w0 must have shape ({d_out}, {d_in}); got ({w_rows}, {w_cols})")

    b_rows, b_cols = _shape(b, "b")
    if b_rows != d_out or (d_out > 0 and b_cols != r):
        raise ValueError(f"b must have shape ({d_out}, {r}); got ({b_rows}, {b_cols})")

    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    scale = alpha / r

    # Forward.
    ax = _matvec(a, x)                       # (r,)
    bax = _matvec(b, ax)                     # (d_out,)
    base = _matvec(w0, x)                    # (d_out,)
    y = [base[i] + scale * bax[i] for i in range(d_out)]

    # grad_b = scale * outer(dy, a @ x)  -> (d_out, r)
    s_ax = [scale * v for v in ax]
    grad_b = [[dy[i] * s_ax[k] for k in range(r)] for i in range(d_out)]

    # grad_a = scale * outer(b.T @ dy, x)  -> (r, d_in)
    bt_dy = [math.fsum(b[i][k] * dy[i] for i in range(d_out)) for k in range(r)]
    grad_a = [[scale * bt_dy[k] * x[j] for j in range(d_in)] for k in range(r)]

    return y, grad_a, grad_b
