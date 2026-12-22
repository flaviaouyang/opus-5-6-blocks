"""Cache-blocked (tiled) matrix multiplication in pure Python."""


def tiled_matmul(
    a: list[list[float]], b: list[list[float]], tile: int
) -> list[list[float]]:
    """Return the matrix product of ``a`` (n x k) and ``b`` (k x m).

    The row, inner and column ranges are each walked in blocks of ``tile``.
    For any output element the inner index is still visited in ascending order,
    so the floating-point result is bit-identical to the plain triple loop
    for every tile size.

    An ``a`` with no rows has no defined column count, so it is compatible with
    any ``b`` and gives ``[]``. If ``b`` has no rows (k == 0), its column count
    is unknown and taken as 0, giving n empty rows.

    Raises ValueError if ``tile < 1``, if the inner dimensions differ, or if
    either matrix has rows of unequal length.
    """
    if tile < 1:
        raise ValueError(f"tile must be >= 1, got {tile}")

    n = len(a)
    k = len(b)
    m = len(b[0]) if b else 0

    if any(len(row) != len(a[0]) for row in a):
        raise ValueError("rows of a have unequal lengths")
    if any(len(row) != m for row in b):
        raise ValueError("rows of b have unequal lengths")
    if a and len(a[0]) != k:
        raise ValueError(
            f"dimension mismatch: a has {len(a[0])} columns, b has {k} rows"
        )

    c = [[0.0] * m for _ in range(n)]
    for i0 in range(0, n, tile):
        i1 = min(i0 + tile, n)
        for p0 in range(0, k, tile):
            p1 = min(p0 + tile, k)
            for j0 in range(0, m, tile):
                cols = range(j0, min(j0 + tile, m))
                # c[i0:i1, cols] += a[i0:i1, p0:p1] @ b[p0:p1, cols]
                for i in range(i0, i1):
                    a_row = a[i]
                    c_row = c[i]
                    for p in range(p0, p1):
                        a_ip = a_row[p]
                        b_row = b[p]
                        for j in cols:
                            c_row[j] += a_ip * b_row[j]
    return c
