"""Dense matrix multiplication with loop tiling (pure Python, stdlib only)."""


def tiled_matmul(
    a: list[list[float]], b: list[list[float]], tile: int
) -> list[list[float]]:
    """Return the product of ``a`` (n x k) and ``b`` (k x m).

    The row, inner and column ranges are traversed in blocks of ``tile``.
    Terms are added straight into the output in increasing inner index, so
    every entry is summed in the same order as in the plain triple loop and
    the floating-point result is identical for every tile size.

    If ``a`` has no rows the result is ``[]``. If ``b`` has no rows its column
    count is unknowable and is taken as 0.

    Raises ValueError if ``tile < 1``, if the number of columns of ``a``
    differs from the number of rows of ``b``, or if either matrix is ragged.
    """
    if tile < 1:
        raise ValueError(f"tile must be >= 1, got {tile}")

    n = len(a)
    k = len(b)
    m = len(b[0]) if b else 0

    for i, row in enumerate(a):
        if len(row) != k:
            raise ValueError(
                f"row {i} of a has {len(row)} columns but b has {k} rows"
            )
    for p, row in enumerate(b):
        if len(row) != m:
            raise ValueError(f"row {p} of b has {len(row)} columns, expected {m}")

    c = [[0.0] * m for _ in range(n)]

    for i0 in range(0, n, tile):
        i1 = min(i0 + tile, n)
        for p0 in range(0, k, tile):
            p1 = min(p0 + tile, k)
            for j0 in range(0, m, tile):
                j1 = min(j0 + tile, m)
                # c[i0:i1, j0:j1] += a[i0:i1, p0:p1] * b[p0:p1, j0:j1]
                for i in range(i0, i1):
                    a_row = a[i]
                    c_row = c[i]
                    for p in range(p0, p1):
                        a_ip = a_row[p]
                        b_row = b[p]
                        for j in range(j0, j1):
                            c_row[j] += a_ip * b_row[j]

    return c
