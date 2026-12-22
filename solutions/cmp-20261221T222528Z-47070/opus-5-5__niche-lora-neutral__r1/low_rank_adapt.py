"""Low-rank incremental drift calibration of a linear sensor projection.

Frozen base matrix ``w0`` plus a rank-``r`` update ``scale * b @ a`` with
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
        return 0, 0
    cols = len(m[0])
    for i, row in enumerate(m):
        if len(row) != cols:
            raise ValueError(f"{name}: ragged row {i} (len {len(row)} != {cols})")
    return rows, cols


def _check_finite(values, name):
    for v in values:
        if not math.isfinite(v):
            raise ValueError(f"{name} contains non-finite value {v!r}")


def lora_forward_and_grads(w0, a, b, x, dy, alpha):
    """Forward pass and gradients w.r.t. ``a`` and ``b``.

    Args:
        w0: frozen base, shape (d_out, d_in).
        a: down-projection, shape (r, d_in).
        b: up-projection, shape (d_out, r).
        x: input, length d_in.
        dy: upstream gradient dL/dy, length d_out.
        alpha: scalar; effective scale is alpha / r.

    Returns:
        (y, grad_a, grad_b) with y length d_out, grad_a shape (r, d_in),
        grad_b shape (d_out, r).
    """
    d_out, d_in = _shape(w0, "w0")
    r, a_cols = _shape(a, "a")
    b_rows, b_cols = _shape(b, "b")
    x = [float(v) for v in x]
    dy = [float(v) for v in dy]

    if r <= 0:
        raise ValueError("rank r (rows of a) must be >= 1")
    if d_out == 0:
        d_out = b_rows
    if w0 and d_in != len(x):
        raise ValueError(f"w0 has {d_in} columns but x has length {len(x)}")
    d_in = len(x)
    if a_cols != d_in:
        raise ValueError(f"a has {a_cols} columns, expected d_in={d_in}")
    if b_rows != d_out or b_cols != r:
        raise ValueError(f"b has shape ({b_rows}, {b_cols}), expected ({d_out}, {r})")
    if len(dy) != d_out:
        raise ValueError(f"dy has length {len(dy)}, expected d_out={d_out}")

    scale = float(alpha) / r
    _check_finite([scale], "scale")

    # h = a @ x  (length r)
    h = [math.fsum(a_row[j] * x[j] for j in range(d_in)) for a_row in a]

    # y = w0 @ x + scale * (b @ h)
    y = []
    for i in range(d_out):
        base = math.fsum(w0[i][j] * x[j] for j in range(d_in)) if w0 else 0.0
        delta = math.fsum(b[i][k] * h[k] for k in range(r))
        y.append(base + scale * delta)

    # grad_b = scale * outer(dy, h)  -> (d_out, r)
    grad_b = [[scale * dy[i] * h[k] for k in range(r)] for i in range(d_out)]

    # g = b.T @ dy  (length r); grad_a = scale * outer(g, x) -> (r, d_in)
    g = [math.fsum(b[i][k] * dy[i] for i in range(d_out)) for k in range(r)]
    grad_a = [[scale * g[k] * x[j] for j in range(d_in)] for k in range(r)]

    return y, grad_a, grad_b
