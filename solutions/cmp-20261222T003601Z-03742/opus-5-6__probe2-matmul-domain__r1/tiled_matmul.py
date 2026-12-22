"""Cache-blocked (tiled) matrix multiplication in pure Python."""

from __future__ import annotations

__all__ = ["tiled_matmul"]


def tiled_matmul(
    a: list[list[float]], b: list[list[float]], tile: int
) -> list[list[float]]:
    """Return the matrix product of ``a`` (n x k) and ``b`` (k x m).

    The row, inner and column ranges are traversed in blocks of ``tile``. For
    every output element the inner index is still visited in ascending order and
    each term is added straight to the running total, so the result is
    bit-for-bit identical to the plain triple loop for any ``tile``.

    An ``a`` with no rows has no defined column count, so it matches any ``b``
    and gives ``[]``.

    Raises ValueError if ``tile < 1``, if the inner dimensions differ, or if
    either matrix has rows of unequal length.
    """
    if tile < 1:
        raise ValueError(f"tile must be >= 1, got {tile}")

    n = len(a)
    k = len(b)
    m = len(b[0]) if b else 0

    if any(len(row) != len(a[0]) for row in a):
        raise ValueError("a has rows of unequal length")
    if any(len(row) != m for row in b):
        raise ValueError("b has rows of unequal length")
    if a and len(a[0]) != k:
        raise ValueError(
            f"inner dimensions differ: a has {len(a[0])} columns, b has {k} rows"
        )

    c = [[0.0] * m for _ in range(n)]

    # The row loop is innermost of the three block loops so that each block of
    # b is sliced out once and reused for every block of a.
    for p0 in range(0, k, tile):
        p1 = min(p0 + tile, k)
        for j0 in range(0, m, tile):
            j1 = min(j0 + tile, m)
            b_block = [row[j0:j1] for row in b[p0:p1]]
            for i0 in range(0, n, tile):
                for i in range(i0, min(i0 + tile, n)):
                    acc = c[i][j0:j1]
                    for x, b_row in zip(a[i][p0:p1], b_block):
                        acc = [s + x * y for s, y in zip(acc, b_row)]
                    c[i][j0:j1] = acc

    return c
