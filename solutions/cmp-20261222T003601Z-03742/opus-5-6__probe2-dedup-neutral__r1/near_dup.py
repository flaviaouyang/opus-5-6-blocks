"""Exact near-duplicate removal for integer sequences (Jaccard over n-shingles).

The result is identical to comparing every sequence with every kept one, but
most comparisons are avoided with an inverted index. Shingles are put in one
global order, rarest first, and a pair is only considered at its first common
shingle. If that shingle is at position i of A and j of B, the overlap is at
most min(len(A) - i, len(B) - j), which bounds the similarity from above.

Every bound is evaluated with the same `overlap / union < threshold` float
expression as the real test. Correctly rounded division is monotonic, so the
pruning can never disagree with the exact comparison, even at the boundary.
"""

from collections import Counter

__all__ = ["dedup"]


def _shingles(doc, n):
    seq = tuple(doc)
    if len(seq) < n:
        return {seq}
    return {seq[i:i + n] for i in range(len(seq) - n + 1)}


def dedup(docs, n, threshold):
    """Return ascending indices of the sequences kept by a greedy in-order pass.

    A sequence is kept only if its Jaccard similarity to every sequence
    already kept is strictly less than `threshold`.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if not threshold > 0:  # similarity is never below 0: only the first survives
        return [0] if len(docs) else []
    if threshold > 1:  # similarity is never above 1: everything survives
        return list(range(len(docs)))

    # Map shingles to small ints and drop exact repeats of a shingle set. A
    # repeat always shares the fate "not kept": either the earlier copy was
    # kept (similarity 1), or whatever eliminated it eliminates the repeat too.
    ids = {}
    seen_sets = set()
    unique = []  # (index in docs, frozenset of shingle ids)
    for index, doc in enumerate(docs):
        s = frozenset([ids.setdefault(g, len(ids)) for g in _shingles(doc, n)])
        if s not in seen_sets:
            seen_sets.add(s)
            unique.append((index, s))
    del ids, seen_sets

    freq = Counter()
    for _, s in unique:
        freq.update(s)

    # Renumber the shingles so that sorting plain ints means rarest first.
    order = sorted(freq, key=freq.__getitem__)
    rank = {g: r for r, g in enumerate(order)}
    # Ranks below this occur in a single set, so they can never match anything.
    first_shared = sum(1 for c in freq.values() if c == 1)
    del order, freq

    kept = []
    index_of = {}  # rank -> [(kept set, its size, shingles left from this one)]
    for index, s in unique:
        ranks = sorted([rank[g] for g in s])
        size = len(ranks)

        # Shingles that can be the first one shared with a similar enough set.
        prefix = []  # (rank, shingles left including this one)
        for i, r in enumerate(ranks):
            left = size - i
            if left / size < threshold:
                break
            if r >= first_shared:
                prefix.append((r, left))

        if _has_match(s, size, prefix, index_of, threshold):
            continue
        kept.append(index)
        for r, left in prefix:
            index_of.setdefault(r, []).append((s, size, left))
    return kept


def _has_match(s, size, prefix, index_of, threshold):
    checked = set()
    for r, left in prefix:
        for other, other_size, other_left in index_of.get(r, ()):
            most = left if left < other_left else other_left
            total = size + other_size
            if most / (total - most) < threshold:
                continue
            key = id(other)  # `other` is kept alive by the index
            if key in checked:
                continue
            checked.add(key)
            common = len(s & other)
            if common / (total - common) >= threshold:
                return True
    return False
