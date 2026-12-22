"""Streaming, block-wise softmax-weighted aggregation in pure Python.

Computes ``softmax(Q K^T / sqrt(d)) V`` one block of keys at a time, without
ever materializing the ``n_q x n_k`` similarity matrix. For each query ``i``
three running quantities are carried across key blocks:

    m_i  running max of the scores seen so far
    l_i  running normalizer,   sum_j exp(s_ij - m_i)
    o_i  running weighted sum, sum_j exp(s_ij - m_i) * v_j

For a new block with local max ``b_i``:

    m_i' = max(m_i, b_i)
    a_i  = exp(m_i - m_i')                      # re-base the old state
    l_i' = a_i * l_i + sum_{j in block} exp(s_ij - m_i')
    o_i' = a_i * o_i + sum_{j in block} exp(s_ij - m_i') * v_j

and the result is ``o_i / l_i``. Every exponent is <= 0, so nothing can
overflow, and ``l_i >= 1`` up to rounding, so the division is safe.

Working memory beyond the inputs is O(n_q * d_v) for the state plus
O(block_size * (d + d_v)) for the current block. Time is
O(n_q * n_k * (d + d_v)), the same as the dense computation.
"""

import math
from operator import mul

__all__ = ["OnlineSoftmaxAggregator", "tiled_weighted_aggregate"]


def _to_rows(x, name, width=None):
    """Copy a 2-D sequence into lists of floats, checking the row widths."""
    rows = [list(map(float, row)) for row in x]
    if width is None and rows:
        width = len(rows[0])
    for i, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(
                f"{name} row {i} has length {len(row)}, expected {width}"
            )
    return rows


class OnlineSoftmaxAggregator:
    """Online-softmax state for a fixed set of queries.

    Call ``update`` with successive key/value blocks (of any sizes), then
    ``finalize``. ``finalize`` does not modify the state, so it can also be
    used to read the result over the keys seen so far.
    """

    def __init__(self, q):
        self._q = _to_rows(q, "q")
        self._d = len(self._q[0]) if self._q else None
        if self._d == 0:
            raise ValueError("q must have at least one feature")
        self._d_v = None
        self._m = [-math.inf] * len(self._q)
        self._l = [0.0] * len(self._q)
        self._o = None

    def update(self, k_block, v_block):
        """Fold one block of keys and values into the running state.

        If this raises for a non-finite score, the state may be partially
        updated and the aggregator should be discarded.
        """
        k_block = _to_rows(k_block, "k", self._d)
        v_block = _to_rows(v_block, "v", self._d_v)
        if len(k_block) != len(v_block):
            raise ValueError(
                f"k and v must have the same number of rows, "
                f"got {len(k_block)} and {len(v_block)}"
            )
        if not k_block:
            return

        if self._o is None:
            self._d_v = len(v_block[0])
            self._o = [[0.0] * self._d_v for _ in self._q]

        # Transposed once per block so each output column is a dot product.
        v_columns = list(zip(*v_block))

        for i, q_row in enumerate(self._q):
            # Divide after the dot product, matching the dense definition.
            scale = math.sqrt(self._d)
            scores = [sum(map(mul, q_row, k_row)) / scale for k_row in k_block]
            if not all(map(math.isfinite, scores)):
                raise ValueError(f"non-finite similarity score for query {i}")

            m_old = self._m[i]
            m_new = max(m_old, max(scores))
            # On the first block m_old is -inf, so alpha is exactly 0.
            alpha = math.exp(m_old - m_new)
            weights = [math.exp(s - m_new) for s in scores]

            self._m[i] = m_new
            self._l[i] = alpha * self._l[i] + sum(weights)
            self._o[i] = [
                alpha * o + sum(map(mul, weights, column))
                for o, column in zip(self._o[i], v_columns)
            ]

    def finalize(self):
        """Return the normalized ``n_q x d_v`` result as a list of lists."""
        if not self._q:
            return []
        if self._o is None:
            raise ValueError("softmax over zero keys is undefined")
        return [[o / l for o in row] for row, l in zip(self._o, self._l)]


def tiled_weighted_aggregate(q, k, v, block_size):
    """Compute ``softmax(Q K^T / sqrt(d)) V`` in blocks of ``block_size`` keys.

    Args:
        q: ``n_q x d`` queries, as a sequence of rows.
        k: ``n_k x d`` keys, as a sliceable sequence of rows.
        v: ``n_k x d_v`` values, as a sliceable sequence of rows.
        block_size: Number of keys per block, a positive int. The last block
            may be smaller. Affects the result only at rounding level.

    Returns:
        The ``n_q x d_v`` result as a list of lists of floats.

    Raises:
        TypeError: ``block_size`` is not an int.
        ValueError: ``block_size`` is not positive, shapes are inconsistent,
            there are no keys, or a similarity score is not finite.
    """
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError("block_size must be an int")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    n_k = len(k)
    if n_k != len(v):
        raise ValueError(
            f"k and v must have the same number of rows, got {n_k} and {len(v)}"
        )
    if n_k == 0:
        raise ValueError("softmax over zero keys is undefined")

    state = OnlineSoftmaxAggregator(q)
    for start in range(0, n_k, block_size):
        stop = start + block_size
        state.update(k[start:stop], v[start:stop])
    return state.finalize()
