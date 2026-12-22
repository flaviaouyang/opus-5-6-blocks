"""Streaming, tiled softmax-weighted aggregation in pure Python.

Computes ``softmax(Q K^T / sqrt(d)) V`` one block of keys at a time using the
online-softmax recurrence, so the N x M similarity matrix is never formed.

For each query ``i`` three pieces of running state are kept:

    m_i  running max of the scores seen so far
    l_i  running normalizer,     sum_j exp(s_ij - m_i)
    o_i  running weighted sum,   sum_j exp(s_ij - m_i) * v_j

When a new key block raises the max from ``m`` to ``m'``, the old ``l_i`` and
``o_i`` are multiplied by ``exp(m - m')`` to re-express them relative to the new
max, then the block's own terms are added. The result is ``o_i / l_i``. All
exponents are <= 0, so large scores cannot overflow ``exp``.

Working memory is O(N * d_v + block_size * (d + d_v)); time is O(N * M * (d + d_v)).
"""

import math
from itertools import islice

__all__ = ["OnlineSoftmaxAggregator", "tiled_weighted_aggregate"]


def _to_rows(matrix, name, width=None):
    """Copy ``matrix`` to a list of float lists, checking that it is rectangular."""
    rows = [[float(x) for x in row] for row in matrix]
    for i, row in enumerate(rows):
        if width is None:
            width = len(row)
        if len(row) != width:
            raise ValueError(
                f"{name} row {i} has length {len(row)}, expected {width}"
            )
    return rows


class OnlineSoftmaxAggregator:
    """Running softmax aggregation for a fixed set of queries.

    Call :meth:`update` for each block of keys and values as it arrives, then
    :meth:`result`. ``result`` does not consume the state, so it can also be
    read between updates.
    """

    def __init__(self, q):
        self._q = _to_rows(q, "q")
        self._d = len(self._q[0]) if self._q else None
        if self._d == 0:
            raise ValueError("q must have at least one feature column")
        self._scale = math.sqrt(self._d) if self._d else 1.0
        self._d_v = None
        self._m = [-math.inf] * len(self._q)
        self._l = [0.0] * len(self._q)
        self._o = None
        self._keys_seen = 0

    def update(self, k_block, v_block):
        """Fold one block of keys and their values into the running state.

        If this raises ``ValueError``, discard the aggregator: some queries may
        already have absorbed the block.
        """
        keys = _to_rows(k_block, "k", self._d)
        values = _to_rows(v_block, "v", self._d_v)
        if len(keys) != len(values):
            raise ValueError(
                f"k and v must have the same number of rows, "
                f"got {len(keys)} and {len(values)}"
            )
        if not keys:
            return
        if self._o is None:
            self._d_v = len(values[0])
            self._o = [[0.0] * self._d_v for _ in self._q]

        exp = math.exp
        scale = self._scale
        for i, query in enumerate(self._q):
            scores = [
                sum(a * b for a, b in zip(query, key)) / scale for key in keys
            ]
            # Checked individually because max() can silently skip a NaN.
            if not all(map(math.isfinite, scores)):
                raise ValueError(f"non-finite similarity score for query {i}")

            m_old = self._m[i]
            m_new = max(m_old, max(scores))
            weights = [exp(s - m_new) for s in scores]

            acc = self._o[i]
            norm = self._l[i]
            if m_new > m_old:
                # On the first block m_old is -inf, giving a decay of exactly 0.
                decay = exp(m_old - m_new)
                norm *= decay
                acc = [x * decay for x in acc]
            for w, value in zip(weights, values):
                acc = [x + w * y for x, y in zip(acc, value)]

            self._m[i] = m_new
            self._l[i] = norm + sum(weights)
            self._o[i] = acc

        self._keys_seen += len(keys)

    def result(self):
        """Return the normalized aggregate as an N x d_v list of lists."""
        if not self._keys_seen:
            raise ValueError("softmax over zero keys is undefined")
        # l_i >= 1 up to rounding: the max key itself contributes exp(0).
        return [[x / norm for x in acc] for acc, norm in zip(self._o, self._l)]


def tiled_weighted_aggregate(q, k, v, block_size):
    """Return ``softmax(q k^T / sqrt(d)) v`` computed over blocks of keys.

    Args:
        q: N x d queries.
        k: M x d keys. Any iterable of rows, including a generator.
        v: M x d_v values, in the same order as ``k``. Any iterable of rows.
        block_size: Number of keys per block, a positive integer. The last
            block may be smaller.

    Returns:
        N x d_v list of lists of floats.

    Raises:
        TypeError: ``block_size`` is not an integer.
        ValueError: ``block_size < 1``, mismatched shapes, no keys, or a
            non-finite similarity score.
    """
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError("block_size must be an int")
    if block_size < 1:
        raise ValueError("block_size must be >= 1")

    aggregator = OnlineSoftmaxAggregator(q)
    k_rows, v_rows = iter(k), iter(v)
    while True:
        k_block = list(islice(k_rows, block_size))
        v_block = list(islice(v_rows, block_size))
        if not k_block and not v_block:
            return aggregator.result()
        aggregator.update(k_block, v_block)
