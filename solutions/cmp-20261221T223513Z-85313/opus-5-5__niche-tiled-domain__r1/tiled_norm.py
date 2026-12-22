"""Streaming block-wise (tiled) online-softmax weighted aggregation.

Computes  O = softmax(Q K^T / sqrt(d)) V  without materializing the full
(n_q x n_k) similarity matrix. Keys/values are consumed in blocks of
`block_size`; for each query row we keep

    m_i : running max of scores seen so far
    l_i : running normalizer  sum_j exp(s_ij - m_i)
    acc : running unnormalized output  sum_j exp(s_ij - m_i) * v_j

When a new block raises the max from m_old to m_new, previous state is
rescaled by exp(m_old - m_new). The final output is acc / l_i.

Pure Python: inputs are sequences of sequences of floats (row-major).
Peak extra memory per query row is O(block_size + d_v).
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
        raise ValueError("k/v must contain at least one row")
    if len(q) == 0:
        return None, None
    d = len(q[0])
    if d == 0:
        raise ValueError("feature dimension must be > 0")
    if any(len(row) != d for row in q) or any(len(row) != d for row in k):
        raise ValueError("all q and k rows must have the same dimension")
    dv = len(v[0])
    if any(len(row) != dv for row in v):
        raise ValueError("all v rows must have the same dimension")
    return d, dv


def tiled_weighted_aggregate(q, k, v, block_size):
    """Online-softmax attention over key/value blocks.

    Args:
        q: n_q x d   queries
        k: n_k x d   keys
        v: n_k x d_v values
        block_size: number of keys processed per tile

    Returns:
        n_q x d_v list of lists equal to softmax(q k^T / sqrt(d)) v.
    """
    d, dv = _validate(q, k, v, block_size)
    if d is None:
        return []
    scale = 1.0 / math.sqrt(d)
    n_k = len(k)
    exp = math.exp
    out = []

    for qi in q:
        m_i = -math.inf
        l_i = 0.0
        acc = [0.0] * dv

        for start in range(0, n_k, block_size):
            stop = min(start + block_size, n_k)

            # Scores for this tile only.
            scores = [
                sum(a * b for a, b in zip(qi, k[j])) * scale
                for j in range(start, stop)
            ]
            m_new = max(m_i, max(scores))

            # Rescale previous running state to the new max.
            if m_i != m_new:
                alpha = exp(m_i - m_new)  # exp(-inf) == 0.0 on first block
                l_i *= alpha
                for c in range(dv):
                    acc[c] *= alpha

            # Accumulate this tile.
            for off, s in enumerate(scores):
                p = exp(s - m_new)
                l_i += p
                vj = v[start + off]
                for c in range(dv):
                    acc[c] += p * vj[c]

            m_i = m_new

        inv_l = 1.0 / l_i
        out.append([a * inv_l for a in acc])

    return out


def dense_weighted_aggregate(q, k, v):
    """Reference implementation materializing the full score row."""
    d, dv = _validate(q, k, v)
    if d is None:
        return []
    scale = 1.0 / math.sqrt(d)
    out = []
    for qi in q:
        s = [sum(a * b for a, b in zip(qi, kj)) * scale for kj in k]
        m = max(s)
        p = [math.exp(x - m) for x in s]
        z = sum(p)
        out.append([sum(p[j] * v[j][c] for j in range(len(k))) / z for c in range(dv)])
    return out


def _self_test():
    import random

    rng = random.Random(0)
    worst = 0.0
    for n_q, n_k, d, dv in [(1, 1, 1, 1), (3, 7, 4, 5), (8, 33, 16, 8), (5, 64, 32, 3)]:
        for scale in (1.0, 10.0, 100.0):  # large scales stress the rescaling
            q = [[rng.gauss(0, scale) for _ in range(d)] for _ in range(n_q)]
            k = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n_k)]
            v = [[rng.gauss(0, 1) for _ in range(dv)] for _ in range(n_k)]
            ref = dense_weighted_aggregate(q, k, v)
            for bs in (1, 2, 3, 5, 16, n_k, n_k + 10):
                got = tiled_weighted_aggregate(q, k, v, bs)
                for r1, r2 in zip(got, ref):
                    for a, b in zip(r1, r2):
                        err = abs(a - b)
                        worst = max(worst, err)
                        assert err < 1e-9, (n_q, n_k, d, dv, scale, bs, err)
    print(f"all tests passed; max abs error = {worst:.3e}")


if __name__ == "__main__":
    _self_test()
