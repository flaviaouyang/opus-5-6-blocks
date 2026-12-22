"""Cache-blocked (tiled) matrix multiplication in pure Python."""

from __future__ import annotations


def tiled_matmul(
    a: list[list[float]], b: list[list[float]], tile: int
) -> list[list[float]]:
    """Return the matrix product of ``a`` (n x k) and ``b`` (k x m).

    The row, inner and column ranges are each walked in blocks of ``tile``.
    For every output element the inner index is still visited in increasing
    order and added straight into the output, so the result is bit-identical
    to the plain triple loop, not merely close to it.

    A matrix with no rows has no recorded width: ``a == []`` gives ``[]``, and
    ``b == []`` is treated as 0 x 0.

    Raises ValueError if ``tile < 1``, if the number of columns of ``a``
    differs from the number of rows of ``b``, or if ``b`` is ragged.
    """
    if tile < 1:
        raise ValueError(f"tile must be >= 1, got {tile}")

    n = len(a)
    k = len(b)
    m = len(b[0]) if b else 0

    for i, row in enumerate(a):
        if len(row) != k:
            raise ValueError(
                f"shape mismatch: row {i} of a has {len(row)} columns, "
                f"but b has {k} rows"
            )
    for p, row in enumerate(b):
        if len(row) != m:
            raise ValueError(
                f"b is ragged: row {p} has {len(row)} columns, expected {m}"
            )

    c = [[0.0] * m for _ in range(n)]

    for i0 in range(0, n, tile):
        i1 = min(i0 + tile, n)
        for p0 in range(0, k, tile):
            p1 = min(p0 + tile, k)
            for j0 in range(0, m, tile):
                j1 = min(j0 + tile, m)
                # c[i0:i1][j0:j1] += a[i0:i1][p0:p1] @ b[p0:p1][j0:j1]
                for i in range(i0, i1):
                    a_row = a[i]
                    c_row = c[i]
                    for p in range(p0, p1):
                        a_ip = a_row[p]
                        b_row = b[p]
                        for j in range(j0, j1):
                            c_row[j] += a_ip * b_row[j]

    return c
