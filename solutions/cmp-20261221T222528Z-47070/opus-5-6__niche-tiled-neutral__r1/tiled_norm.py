"""Streaming, block-wise softmax-weighted aggregation in pure Python.

Computes ``softmax(Q K^T / sqrt(d)) V`` one tile of keys at a time, using the
online-softmax recurrence instead of building the full similarity matrix.

For query ``i`` the state carried between key blocks is

    m_i  running maximum of the scores seen so far
    l_i  running normalizer,   sum_j exp(s_ij - m_i)
    o_i  running weighted sum, sum_j exp(s_ij - m_i) * v_j

When a block raises the maximum from ``m_i`` to ``m'``, the old ``l_i`` and
``o_i`` are multiplied by ``exp(m_i - m')`` to re-express them relative to
``m'``. Every exponent is therefore <= 0, so ``exp`` cannot overflow. The result
is ``o_i / l_i``, with the division done once, after the last block.

With ``n`` queries, ``d_v`` value columns and block size ``B``, working memory is
``O(n * d_v + B * (d + d_v))``, independent of the number of keys.
"""

from itertools import islice
from math import exp, inf, isfinite, sqrt
from operator import mul

__all__ = ["tiled_weighted_aggregate"]


def _read_block(rows, size):
    """Take up to ``size`` rows from an iterator, as lists of floats."""
    return [[float(x) for x in row] for row in islice(rows, size)]


def _check_width(rows, width, name):
    for row in rows:
        if len(row) != width:
            raise ValueError(
                f"{name} has a row of length {len(row)}, expected {width}"
            )


def tiled_weighted_aggregate(q, k, v, block_size):
    """Return ``softmax(q k^T / sqrt(d)) v`` without forming ``q k^T``.

    Args:
        q: ``n`` query rows of length ``d``.
        k: ``m >= 1`` key rows of length ``d``.
        v: ``m`` value rows, all of the same length ``d_v``.
        block_size: number of keys per tile, a positive integer. It need not
            divide ``m``.

    ``k`` and ``v`` may be any iterables, including generators. They are read
    once, in lockstep, holding at most ``block_size`` rows of each.

    Returns:
        A list of ``n`` rows, each a list of ``d_v`` floats.

    Raises:
        TypeError: if ``block_size`` is not an integer.
        ValueError: if ``block_size < 1``, shapes are inconsistent, there are no
            keys, or a score is NaN or infinite.
    """
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError("block_size must be an int")
    if block_size < 1:
        raise ValueError("block_size must be at least 1")

    queries = [[float(x) for x in row] for row in q]
    if not queries:
        return []
    d = len(queries[0])
    if d == 0:
        raise ValueError("q rows must not be empty")
    _check_width(queries, d, "q")
    root_d = sqrt(d)

    m = [-inf] * len(queries)
    l = [0.0] * len(queries)
    o = None  # allocated once the first block reveals d_v

    k_rows, v_rows = iter(k), iter(v)
    while True:
        k_block = _read_block(k_rows, block_size)
        v_block = _read_block(v_rows, block_size)
        if len(k_block) != len(v_block):
            raise ValueError("k and v must have the same number of rows")
        if not k_block:
            break

        if o is None:
            d_v = len(v_block[0])
            o = [[0.0] * d_v for _ in queries]
        _check_width(k_block, d, "k")
        _check_width(v_block, d_v, "v")
        v_columns = list(zip(*v_block))

        for i, query in enumerate(queries):
            scores = [sum(map(mul, query, key)) / root_d for key in k_block]
            # max() can silently skip NaN, so check explicitly.
            if not all(map(isfinite, scores)):
                raise ValueError(f"non-finite score for query {i}")

            m_new = max(m[i], max(scores))
            decay = exp(m[i] - m_new)  # 0.0 on the first block, as m[i] is -inf
            weights = [exp(s - m_new) for s in scores]

            m[i] = m_new
            l[i] = l[i] * decay + sum(weights)
            o[i] = [
                acc * decay + sum(map(mul, weights, column))
                for acc, column in zip(o[i], v_columns)
            ]

    if o is None:
        raise ValueError("k and v must contain at least one row")
    # l_i >= ~1 always: the key attaining the maximum contributes exp(0).
    return [[x / norm for x in row] for row, norm in zip(o, l)]
