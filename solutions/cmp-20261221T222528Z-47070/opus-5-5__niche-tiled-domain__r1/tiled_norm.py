"""Streaming block-wise (tiled) online-softmax weighted aggregation.

Computes  O = softmax(Q K^T / sqrt(d)) V  without ever materializing the full
N x M similarity matrix. Keys/values are consumed in blocks of `block_size`;
for each query row i we keep:

    m_i  : running maximum of the scaled scores seen so far
    l_i  : running normalizer  sum_j exp(s_ij - m_i)
    acc_i: running unnormalized output  sum_j exp(s_ij - m_i) * v_j

When a new block arrives with block max m_blk, the new running max is
m_new = max(m_i, m_blk) and the old statistics are rescaled by
alpha = exp(m_i - m_new) before adding the block's contributions:

    l_i   <- alpha * l_i   + sum_j exp(s_ij - m_new)
    acc_i <- alpha * acc_i + sum_j exp(s_ij - m_new) * v_j

The final output is acc_i / l_i. Peak extra memory per query row is
O(block_size + d_v) instead of O(M).

Pure Python (standard library only). Inputs are sequences of sequences of
floats: q is N x d, k is M x d, v is M x d_v.
"""

from __future__ import annotations

import math
from typing import List, Sequence

Matrix = Sequence[Sequence[float]]

__all__ = ["tiled_weighted_aggregate", "dense_weighted_aggregate"]


def _validate(q: Matrix, k: Matrix, v: Matrix) -> tuple[int, int]:
    if len(k) != len(v):
        raise ValueError(f"k and v must have the same number of rows ({len(k)} != {len(v)})")
    if len(k) == 0:
        raise ValueError("k/v must contain at least one row (softmax over empty set is undefined)")
    d = len(k[0])
    if d == 0:
        raise ValueError("feature dimension d must be > 0")
    for row in q:
        if len(row) != d:
            raise ValueError("all q rows must have the same dimension as k rows")
    for row in k:
        if len(row) != d:
            raise ValueError("all k rows must have the same dimension")
    d_v = len(v[0])
    for row in v:
        if len(row) != d_v:
            raise ValueError("all v rows must have the same dimension")
    return d, d_v


def tiled_weighted_aggregate(q: Matrix, k: Matrix, v: Matrix, block_size: int) -> List[List[float]]:
    """Return softmax(q k^T / sqrt(d)) v computed with streaming key/value blocks.

    Args:
        q: N x d queries.
        k: M x d keys.
        v: M x d_v values.
        block_size: number of key/value rows processed per tile (>= 1).

    Returns:
        N x d_v list of lists of floats.
    """
    if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    d, d_v = _validate(q, k, v)
    scale = 1.0 / math.sqrt(d)
    n_keys = len(k)
    out: List[List[float]] = []

    for q_row in q:
        m_i = -math.inf          # running max
        l_i = 0.0                # running normalizer
        acc = [0.0] * d_v        # running unnormalized output

        for start in range(0, n_keys, block_size):
            stop = min(start + block_size, n_keys)

            # Scores for this tile only: O(block_size) memory.
            scores = [math.fsum(a * b for a, b in zip(q_row, k[j])) * scale
                      for j in range(start, stop)]
            m_blk = max(scores)
            m_new = max(m_i, m_blk)

            # Rescale previous statistics to the new reference max.
            alpha = math.exp(m_i - m_new) if m_i != -math.inf else 0.0
            p = [math.exp(s - m_new) for s in scores]

            l_i = alpha * l_i + math.fsum(p)
            for c in range(d_v):
                acc[c] = alpha * acc[c] + math.fsum(
                    p_j * v[start + t][c] for t, p_j in enumerate(p)
                )
            m_i = m_new

        inv_l = 1.0 / l_i
        out.append([a * inv_l for a in acc])

    return out


def dense_weighted_aggregate(q: Matrix, k: Matrix, v: Matrix) -> List[List[float]]:
    """Reference implementation that materializes the full score row (for testing)."""
    d, d_v = _validate(q, k, v)
    scale = 1.0 / math.sqrt(d)
    out: List[List[float]] = []
    for q_row in q:
        scores = [math.fsum(a * b for a, b in zip(q_row, k_row)) * scale for k_row in k]
        m = max(scores)
        p = [math.exp(s - m) for s in scores]
        z = math.fsum(p)
        out.append([math.fsum(p_j * v_row[c] for p_j, v_row in zip(p, v)) / z
                    for c in range(d_v)])
    return out


def _self_test() -> None:
    import random

    rng = random.Random(0)
    worst = 0.0
    for trial in range(60):
        n = rng.randint(1, 9)
        m = rng.randint(1, 37)
        d = rng.randint(1, 16)
        d_v = rng.randint(1, 12)
        mag = rng.choice([0.1, 1.0, 10.0, 100.0])  # include large logits
        q = [[rng.gauss(0, mag) for _ in range(d)] for _ in range(n)]
        k = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(m)]
        v = [[rng.gauss(0, 1) for _ in range(d_v)] for _ in range(m)]
        ref = dense_weighted_aggregate(q, k, v)
        for bs in (1, 2, 3, 7, m, m + 5):
            got = tiled_weighted_aggregate(q, k, v, bs)
            err = max(abs(a - b) for ra, rb in zip(got, ref) for a, b in zip(ra, rb))
            worst = max(worst, err)
            assert err < 1e-9, (trial, bs, err)
    print(f"self-test passed; max abs error = {worst:.3e}")


if __name__ == "__main__":
    _self_test()
