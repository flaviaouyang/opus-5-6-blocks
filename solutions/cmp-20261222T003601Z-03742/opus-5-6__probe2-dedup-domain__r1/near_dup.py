"""Exact greedy near-duplicate removal by shingle-set Jaccard similarity.

Pure Python, standard library only.

The result is exactly what the naive greedy algorithm produces (compare every
sequence with every sequence already kept). Candidate pruning uses a size
filter and a prefix filter. Both are built to be conservative, so they never
drop a pair that the final check would reject. The final check uses the same
expression as the specification, ``len(A & B) / len(A | B) < threshold``.
"""

from fractions import Fraction
import math
import operator

__all__ = ["dedup"]


def _shingles(seq, n):
    s = tuple(seq)
    if len(s) < n:
        return {s}
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def _ceil_mul(frac, k):
    """Exact ceil(frac * k) for a Fraction and an int."""
    return -((-frac.numerator * k) // frac.denominator)


def dedup(docs, n, threshold):
    """Greedily keep each doc whose Jaccard similarity to every kept doc is < threshold.

    Returns the kept indices in ascending order.
    """
    n = operator.index(n)
    if n < 0:
        raise ValueError("n must be non-negative")
    docs = list(docs)
    if not docs:
        return []

    # Similarity is always in [0, 1]. Both checks are written so that NaN is
    # treated as "never strictly greater", which matches `sim < nan` being False.
    if not threshold > 0:
        # No similarity can be < threshold, so only the first doc is kept.
        return [0]
    if threshold > 1:
        # Every similarity is < threshold, so every doc is kept.
        return list(range(len(docs)))

    # Pass 1: document frequency of each shingle. The global order puts rare
    # shingles first (ties broken by first appearance), which keeps the
    # prefixes selective.
    df = {}
    for doc in docs:
        for sh in _shingles(doc, n):
            df[sh] = df.get(sh, 0) + 1
    rank = {sh: r for r, sh in enumerate(sorted(df, key=df.__getitem__))}
    del df

    # Lower bound used only for pruning. It sits a little below the threshold
    # so that rounding in the float comparison can never cause a real match
    # to be pruned.
    t_float = float(threshold)
    lo = Fraction(t_float) * (1 - Fraction(1, 10**9))
    lo_size = float(lo) * (1 - 1e-12)

    kept = []        # kept doc indices, ascending
    kept_sets = {}   # doc index -> frozenset of shingle ranks
    index = {}       # shingle rank -> kept doc indices whose prefix contains it

    for i, doc in enumerate(docs):
        ids = sorted(rank[sh] for sh in _shingles(doc, n))
        size_a = len(ids)
        set_a = frozenset(ids)
        # If J(A, B) >= threshold then |A & B| >= ceil(lo * |A|), so the
        # first |A| - ceil(lo*|A|) + 1 ranks of A and B have a rank in common.
        prefix_len = size_a - _ceil_mul(lo, size_a) + 1
        prefix = ids[:prefix_len]

        duplicate = False
        seen = set()
        for r in prefix:
            bucket = index.get(r)
            if not bucket:
                continue
            for j in bucket:
                if j in seen:
                    continue
                seen.add(j)
                set_b = kept_sets[j]
                size_b = len(set_b)
                # Size filter: J <= min(|A|,|B|) / max(|A|,|B|).
                if size_a <= size_b:
                    if size_a < lo_size * size_b:
                        continue
                elif size_b < lo_size * size_a:
                    continue
                inter = len(set_a & set_b)
                union = size_a + size_b - inter
                if not (inter / union < threshold):
                    duplicate = True
                    break
            if duplicate:
                break

        if duplicate:
            continue
        kept.append(i)
        kept_sets[i] = set_a
        for r in prefix:
            bucket = index.get(r)
            if bucket is None:
                index[r] = [i]
            else:
                bucket.append(i)

    return kept
