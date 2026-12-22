"""Exact greedy near-duplicate filtering by Jaccard similarity of n-gram shingles.

Pure Python, standard library only.

``dedup(docs, n, threshold)`` walks ``docs`` in order and keeps a document only
if its Jaccard similarity to every previously *kept* document is strictly less
than ``threshold``.  The result is exact (no MinHash / LSH approximation):
candidate pairs are found with prefix filtering over a global shingle ordering,
and every candidate is verified with the exact Jaccard formula
``len(A & B) / len(A | B)``.
"""

from math import ceil

__all__ = ["dedup", "shingles"]

# Relative safety margin used when deriving prefix lengths from the threshold,
# so that floating-point rounding can only make the filter *less* selective
# (more candidates), never drop a true match.
_EPS = 1e-9


def shingles(seq, n):
    """Return the set of contiguous length-``n`` tuples of ``seq``.

    A sequence shorter than ``n`` has the single shingle ``tuple(seq)``.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    s = tuple(seq)
    if len(s) < n:
        return {s}
    if n == 0:
        return {()}
    if n == 1:
        return {(x,) for x in s}
    return set(zip(*(s[i:] for i in range(n))))


def dedup(docs, n, threshold):
    """Return ascending indices of the documents kept by greedy deduplication.

    A document is kept iff its Jaccard similarity to every already-kept
    document is strictly less than ``threshold``.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    m = len(docs)
    if m == 0:
        return []
    # Similarities lie in [0, 1] (shingle sets are never empty).
    if threshold > 1:
        return list(range(m))
    if not threshold > 0:  # threshold <= 0 or NaN: nothing is "< threshold"
        return [0]

    # Pass 1: document frequency of every shingle.
    rank = {}
    for doc in docs:
        for sh in shingles(doc, n):
            rank[sh] = rank.get(sh, 0) + 1
    # Global order: rarest shingles first (ties by first appearance, since the
    # sort is stable over dict insertion order). Replace counts by rank ids.
    for i, sh in enumerate(sorted(rank, key=rank.__getitem__)):
        rank[sh] = i

    t_safe = threshold * (1.0 - _EPS)

    def prefix_len(size):
        # If J(x, y) >= t then |x & y| >= t * max(|x|, |y|) >= ceil(t*|x|) =: o,
        # and the first |x| - o + 1 tokens (in the global order) of x and of y
        # must share a token.
        o = max(1, ceil(t_safe * size))
        return max(1, min(size, size - o + 1))

    index = {}        # shingle id -> list of positions in kept_sets
    kept = []         # kept document indices
    kept_sets = []    # shingle-id sets of kept documents

    for i, doc in enumerate(docs):
        ids = sorted(rank[sh] for sh in shingles(doc, n))
        size = len(ids)
        prefix = ids[: prefix_len(size)]

        candidates = set()
        for tok in prefix:
            postings = index.get(tok)
            if postings:
                candidates.update(postings)

        is_dup = False
        if candidates:
            s = set(ids)
            for c in candidates:
                other = kept_sets[c]
                inter = len(s & other)
                if not (inter / (size + len(other) - inter) < threshold):
                    is_dup = True
                    break
        else:
            s = None

        if not is_dup:
            pos = len(kept_sets)
            kept.append(i)
            kept_sets.append(s if s is not None else set(ids))
            for tok in prefix:
                postings = index.get(tok)
                if postings is None:
                    index[tok] = [pos]
                else:
                    postings.append(pos)

    return kept
