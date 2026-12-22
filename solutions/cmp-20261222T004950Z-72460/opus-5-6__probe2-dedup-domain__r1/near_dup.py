"""Exact greedy near-duplicate filtering by shingle Jaccard similarity (stdlib only).

Usage:
    from near_dup import dedup
    kept = dedup(docs, n=5, threshold=0.8)
"""

from collections import defaultdict


def _shingles(seq, n):
    """Return the set of contiguous length-n tuples of ``seq``.

    A sequence shorter than ``n`` has the single shingle ``tuple(seq)``.
    """
    seq = tuple(seq)
    if len(seq) < n:
        return {seq}
    return {seq[i:i + n] for i in range(len(seq) - n + 1)}


def dedup(docs, n, threshold):
    """Greedily keep documents whose Jaccard similarity to every previously
    kept document is strictly less than ``threshold``.

    Similarity is computed exactly (no MinHash approximation) as
    ``len(A & B) / len(A | B)`` over shingle sets. Returns the indices of the
    kept documents in ascending order.
    """
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")

    # Inverted index: shingle -> ids (positions in `kept`) of kept docs containing it.
    index = defaultdict(list)
    kept = []        # original indices of kept docs
    kept_sizes = []  # shingle-set sizes of kept docs

    # A pair sharing no shingles has similarity 0 (shingle sets are never
    # empty, so the union is never empty). Whether such a pair blocks a doc
    # depends only on the threshold.
    zero_passes = 0 / 1 < threshold

    for doc_idx, doc in enumerate(docs):
        sh = _shingles(doc, n)
        size = len(sh)

        if kept and not zero_passes:
            # Every kept doc has similarity >= 0 >= threshold: reject.
            continue

        # Count shared shingles with each kept doc via the inverted index.
        counts = defaultdict(int)
        for s in sh:
            bucket = index.get(s)
            if bucket:
                for kid in bucket:
                    counts[kid] += 1

        keep = True
        for kid, inter in counts.items():
            union = size + kept_sizes[kid] - inter
            if not (inter / union < threshold):
                keep = False
                break

        if keep:
            kid = len(kept)
            kept.append(doc_idx)
            kept_sizes.append(size)
            for s in sh:
                index[s].append(kid)

    return kept
