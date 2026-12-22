"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Semantics
---------
* Pair frequency = number of adjacent positions (i, i+1) holding that pair,
  summed over all sequences (overlapping occurrences such as ``a a a`` count
  the pair ``(a, a)`` twice, as in standard BPE).
* Ties in frequency are broken by the lexicographically smallest pair.
* New IDs are assigned sequentially starting at ``max_id + 1`` where
  ``max_id`` is the largest token in the training data.
* Applying a merge replaces occurrences left-to-right, non-overlapping
  (``a a a`` with merge ``(a, a) -> X`` becomes ``X a``).
* Training stops early if no adjacent pairs remain.

Training is incremental: identical sequences are deduplicated and weighted,
pair counts are updated only for sequences touched by each merge, and the
best pair is selected from a lazily-invalidated heap, so each step costs time
proportional to the affected sequences rather than the whole corpus.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]  # ((left, right), new_id)

__all__ = ["train_merges", "encode", "apply_merge"]


def apply_merge(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair`` left-to-right."""
    a, b = pair
    out: List[int] = []
    i, n = 0, len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def _pair_counts(seq: Sequence[int]) -> Counter:
    return Counter(zip(seq, seq[1:]))


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` merges from ``seqs``.

    Returns a list of ``((left, right), new_id)`` in the order learned.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate sequences, keeping multiplicities as weights.
    weights_by_seq = Counter(tuple(s) for s in seqs)
    words: List[List[int]] = [list(s) for s in weights_by_seq]
    weights: List[int] = list(weights_by_seq.values())

    all_tokens = [t for w in words for t in w]
    if not all_tokens or num_merges == 0:
        return []
    for t in all_tokens:
        if not isinstance(t, int) or isinstance(t, bool):
            raise TypeError(f"tokens must be ints, got {t!r}")
    next_id = max(all_tokens) + 1

    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, set] = defaultdict(set)  # pair -> indices of words containing it
    for idx, w in enumerate(words):
        wt = weights[idx]
        for p, c in _pair_counts(w).items():
            counts[p] += c * wt
            where[p].add(idx)

    # Heap entries: (-count, left, right). Stale entries are skipped on pop.
    heap = [(-c, p[0], p[1]) for p, c in counts.items() if c > 0]
    heapq.heapify(heap)

    merges: List[Merge] = []
    while len(merges) < num_merges:
        best = None
        while heap:
            negc, a, b = heapq.heappop(heap)
            if counts.get((a, b), 0) == -negc and negc < 0:
                best = (a, b)
                break
        if best is None:
            break  # no adjacent pairs left

        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        changed: set = set()
        for idx in list(where.pop(best, ())):
            old = words[idx]
            new = apply_merge(old, best, new_id)
            wt = weights[idx]
            old_pc = _pair_counts(old)
            new_pc = _pair_counts(new)
            for p, c in old_pc.items():
                counts[p] -= c * wt
                changed.add(p)
                if p not in new_pc:
                    where[p].discard(idx)
            for p, c in new_pc.items():
                counts[p] += c * wt
                changed.add(p)
                where[p].add(idx)
            words[idx] = new

        for p in changed:
            c = counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p[0], p[1]))
            else:
                counts.pop(p, None)
                where.pop(p, None)
        counts.pop(best, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Encode ``seq`` by applying ``merges`` in training order.

    Equivalent to applying each merge in sequence, but only does work for
    merges whose pair actually appears: at each step it applies the
    lowest-ranked pair present. (A pair involving a merged token always has a
    higher rank than the merge that created that token, so this matches
    sequential application exactly.)
    """
    rank: Dict[Pair, Tuple[int, int]] = {}
    for r, (pair, new_id) in enumerate(merges):
        pair = (pair[0], pair[1])
        if pair not in rank:  # first occurrence wins, as in sequential order
            rank[pair] = (r, new_id)

    tokens = list(seq)
    while len(tokens) >= 2:
        best = None
        for p in zip(tokens, tokens[1:]):
            info = rank.get(p)
            if info is not None and (best is None or info[0] < best[1][0]):
                best = (p, info)
        if best is None:
            break
        tokens = apply_merge(tokens, best[0], best[1][1])
    return tokens


def _reference_train(seqs, num_merges):
    """Naive O(corpus) per step reference implementation (for testing)."""
    words = [list(s) for s in seqs]
    toks = [t for w in words for t in w]
    if not toks:
        return []
    next_id = max(toks) + 1
    merges = []
    for _ in range(num_merges):
        c = Counter()
        for w in words:
            c.update(zip(w, w[1:]))
        if not c:
            break
        best = min(c, key=lambda p: (-c[p], p))
        merges.append((best, next_id))
        words = [apply_merge(w, best, next_id) for w in words]
        next_id += 1
    return merges, words


if __name__ == "__main__":
    import random

    # Hand-checked examples.
    assert apply_merge([1, 1, 1], (1, 1), 9) == [9, 1]
    m = train_merges([[1, 2, 1, 2], [2, 1]], 2)
    # counts: (1,2)=2, (2,1)=2 -> tie -> (1,2) wins; then (5,5)=1 vs (2,1)=1 -> (2,1)
    assert m == [((1, 2), 3), ((2, 1), 4)], m
    assert encode([1, 2, 1, 2], m) == [3, 3]
    assert train_merges([], 5) == [] and train_merges([[7]], 5) == []

    # Randomized cross-check against the naive reference.
    rng = random.Random(0)
    for trial in range(300):
        alpha = rng.randint(1, 4)
        seqs = [[rng.randint(0, alpha) for _ in range(rng.randint(0, 12))]
                for _ in range(rng.randint(1, 8))]
        k = rng.randint(0, 15)
        got = train_merges(seqs, k)
        ref = _reference_train(seqs, k)
        ref_merges, ref_words = ref if ref else ([], seqs)
        assert got == ref_merges, (seqs, k, got, ref_merges)
        for s, w in zip(seqs, ref_words):
            assert encode(s, got) == w, (s, got)
    print("all tests passed")
