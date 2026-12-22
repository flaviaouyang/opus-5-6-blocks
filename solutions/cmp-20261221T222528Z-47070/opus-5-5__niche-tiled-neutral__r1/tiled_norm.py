"""Streaming block-wise (tiled) online-softmax weighted aggregation.

Computes ``softmax(Q K^T / sqrt(d)) V`` in pure Python without ever
materializing the full (n_q x n_k) similarity matrix. Keys/values are
consumed in tiles of ``block_size`` rows; for each query row we keep

    m_i : running maximum of the scaled scores seen so far
    l_i : running normalizer  sum_j exp(s_ij - m_i)
    acc : running unnormalized output  sum_j exp(s_ij - m_i) * v_j

When a new tile raises the max from m_old to m_new, the previous
contributions are rescaled by exp(m_old - m_new), so the final
``acc / l_i`` equals the dense softmax-weighted average exactly (up to
floating-point rounding). Peak extra memory is O(block_size + d_v) per
query row instead of O(n_k).
"""

import math

__all__ = ["tiled_weighted_aggregate", "dense_weighted_aggregate"]


def _validate(q, k, v, block_size=None):
    if block_size is not None:
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
    if len(k) != len(v):
        raise ValueError("k and v must have the same number of rows")
    if len(k) == 0:
        raise ValueError("k and v must contain at least one row")
    d = len(k[0])
    if d == 0:
        raise ValueError("key dimension must be > 0")
    for row in q:
        if len(row) != d:
            raise ValueError("every q row must have the same dimension as k rows")
    for row in k:
        if len(row) != d:
            raise ValueError("all k rows must have the same dimension")
    dv = len(v[0])
    for row in v:
        if len(row) != dv:
            raise ValueError("all v rows must have the same dimension")
    return d, dv


def tiled_weighted_aggregate(q, k, v, block_size):
    """Return softmax(q k^T / sqrt(d)) v computed tile-by-tile over keys.

    Args:
        q: sequence of n_q query vectors, each of length d.
        k: sequence of n_k key vectors, each of length d.
        v: sequence of n_k value vectors, each of length d_v.
        block_size: number of key/value rows processed per tile (>= 1).

    Returns:
        list of n_q lists, each of length d_v.
    """
    d, dv = _validate(q, k, v, block_size)
    scale = 1.0 / math.sqrt(d)
    n_k = len(k)
    out = []

    for qi in q:
        m_i = -math.inf          # running max
        l_i = 0.0                # running normalizer
        acc = [0.0] * dv         # running unnormalized output

        for start in range(0, n_k, block_size):
            stop = min(start + block_size, n_k)

            # Scores for this tile only (O(block_size) memory).
            scores = [
                sum(a * b for a, b in zip(qi, k[j])) * scale
                for j in range(start, stop)
            ]
            block_max = max(scores)
            m_new = m_i if m_i >= block_max else block_max

            # Rescale previous state to the new max (exp(-inf) = 0 on first tile).
            alpha = math.exp(m_i - m_new) if m_i != -math.inf else 0.0
            if alpha != 1.0:
                l_i *= alpha
                for c in range(dv):
                    acc[c] *= alpha

            for s, j in zip(scores, range(start, stop)):
                p = math.exp(s - m_new)
                l_i += p
                vj = v[j]
                for c in range(dv):
                    acc[c] += p * vj[c]

            m_i = m_new

        inv_l = 1.0 / l_i
        out.append([a * inv_l for a in acc])

    return out


def dense_weighted_aggregate(q, k, v):
    """Reference implementation that materializes the full score matrix."""
    d, dv = _validate(q, k, v)
    scale = 1.0 / math.sqrt(d)
    S = [[sum(a * b for a, b in zip(qi, kj)) * scale for kj in k] for qi in q]
    out = []
    for row in S:
        m = max(row)
        w = [math.exp(s - m) for s in row]
        z = sum(w)
        out.append([sum(w[j] * v[j][c] for j in range(len(v))) / z for c in range(dv)])
    return out


if __name__ == "__main__":
    import random

    rng = random.Random(0)
    worst = 0.0
    for trial in range(200):
        n_q = rng.randint(1, 8)
        n_k = rng.randint(1, 40)
        d = rng.randint(1, 16)
        dv = rng.randint(1, 8)
        amp = rng.choice([0.1, 1.0, 10.0, 100.0])  # include large-magnitude scores
        q = [[rng.gauss(0, amp) for _ in range(d)] for _ in range(n_q)]
        k = [[rng.gauss(0, amp) for _ in range(d)] for _ in range(n_k)]
        v = [[rng.gauss(0, 1) for _ in range(dv)] for _ in range(n_k)]
        ref = dense_weighted_aggregate(q, k, v)
        for bs in (1, 2, 3, 7, n_k, n_k + 5):
            got = tiled_weighted_aggregate(q, k, v, bs)
            err = max(abs(a - b) for ra, rb in zip(got, ref) for a, b in zip(ra, rb))
            worst = max(worst, err)
            assert err < 1e-9, (trial, bs, err)
    print(f"all checks passed; max abs error = {worst:.3e}")
