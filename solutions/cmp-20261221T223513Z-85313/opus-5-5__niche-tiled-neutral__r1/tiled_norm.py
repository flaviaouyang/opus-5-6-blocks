"""Streaming block-wise (tiled) online-softmax weighted aggregation.

Computes ``softmax(Q K^T / sqrt(d)) V`` without materializing the full
N x M similarity matrix. Keys/values are consumed in blocks of
``block_size`` rows; for each query row we keep only:

    m_i  - running maximum of the scaled scores seen so far
    l_i  - running softmax normalizer, sum_j exp(s_ij - m_i)
    acc  - running un-normalized output, sum_j exp(s_ij - m_i) * v_j

When a new block raises the max from m_old to m_new, previous state is
rescaled by exp(m_old - m_new), which keeps every exponent <= 0 (no
overflow) and yields a result identical to the dense computation up to
floating-point rounding.

Peak extra memory per query row is O(block_size + d_v).

Pure Python; inputs are sequences of sequences of numbers (lists, tuples,
or anything indexable that yields floats).
"""

import math

__all__ = ["tiled_weighted_aggregate", "dense_weighted_aggregate"]


def _validate(q, k, v, block_size=None):
    if block_size is not None:
        if isinstance(block_size, bool) or not isinstance(block_size, int):
            raise TypeError("block_size must be an int")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
    if len(k) == 0:
        raise ValueError("k must contain at least one key")
    if len(k) != len(v):
        raise ValueError("k and v must have the same number of rows "
                         f"(got {len(k)} and {len(v)})")
    d = len(k[0])
    if d == 0:
        raise ValueError("key dimension d must be positive")
    for row in k:
        if len(row) != d:
            raise ValueError("all rows of k must have the same length")
    for row in q:
        if len(row) != d:
            raise ValueError(f"query rows must have length d={d}")
    dv = len(v[0])
    for row in v:
        if len(row) != dv:
            raise ValueError("all rows of v must have the same length")
    return d, dv


def tiled_weighted_aggregate(q, k, v, block_size):
    """Return softmax(q @ k.T / sqrt(d)) @ v computed tile by tile.

    Args:
        q: N x d queries.
        k: M x d keys (M >= 1).
        v: M x d_v values.
        block_size: number of key/value rows processed per tile.

    Returns:
        N x d_v list of lists of floats.
    """
    d, dv = _validate(q, k, v, block_size)
    scale = 1.0 / math.sqrt(d)
    n_keys = len(k)
    out = []

    for q_row in q:
        q_row = [float(x) for x in q_row]
        m_i = -math.inf          # running max
        l_i = 0.0                # running normalizer
        acc = [0.0] * dv         # running un-normalized output

        for start in range(0, n_keys, block_size):
            stop = min(start + block_size, n_keys)

            # Scores for this tile only: s_j = <q, k_j> / sqrt(d)
            scores = [
                math.fsum(a * b for a, b in zip(q_row, k[j])) * scale
                for j in range(start, stop)
            ]
            m_new = max(m_i, max(scores))

            # Rescale previous state to the new reference max.
            # On the first block m_i = -inf -> correction = 0 (state is 0).
            correction = math.exp(m_i - m_new) if m_i != -math.inf else 0.0
            p = [math.exp(s - m_new) for s in scores]

            l_i = l_i * correction + math.fsum(p)
            for c in range(dv):
                tile_sum = math.fsum(
                    p_j * v[start + jj][c] for jj, p_j in enumerate(p)
                )
                acc[c] = acc[c] * correction + tile_sum
            m_i = m_new

        inv_l = 1.0 / l_i
        out.append([a * inv_l for a in acc])

    return out


def dense_weighted_aggregate(q, k, v):
    """Reference implementation that materializes the full score matrix."""
    d, dv = _validate(q, k, v)
    scale = 1.0 / math.sqrt(d)
    S = [[math.fsum(a * b for a, b in zip(qr, kr)) * scale for kr in k]
         for qr in q]
    out = []
    for row in S:
        m = max(row)
        e = [math.exp(s - m) for s in row]
        z = math.fsum(e)
        out.append([math.fsum(e[j] * v[j][c] for j in range(len(v))) / z
                    for c in range(dv)])
    return out


if __name__ == "__main__":
    import random

    rng = random.Random(0)
    worst = 0.0
    for trial in range(200):
        n, m = rng.randint(1, 8), rng.randint(1, 40)
        d, dv = rng.randint(1, 16), rng.randint(1, 8)
        mag = rng.choice([0.1, 1.0, 10.0, 100.0])
        Q = [[rng.gauss(0, mag) for _ in range(d)] for _ in range(n)]
        K = [[rng.gauss(0, mag) for _ in range(d)] for _ in range(m)]
        V = [[rng.gauss(0, 1) for _ in range(dv)] for _ in range(m)]
        ref = dense_weighted_aggregate(Q, K, V)
        for bs in (1, 2, 3, 7, m, m + 5):
            got = tiled_weighted_aggregate(Q, K, V, bs)
            err = max(abs(a - b) for ra, rb in zip(got, ref)
                      for a, b in zip(ra, rb))
            worst = max(worst, err)
            assert err < 1e-9, (trial, bs, err)
    print(f"all checks passed; max abs error = {worst:.3e}")
