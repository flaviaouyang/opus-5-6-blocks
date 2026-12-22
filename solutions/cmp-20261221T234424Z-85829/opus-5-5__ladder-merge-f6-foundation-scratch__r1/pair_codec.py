"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

API
---
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merges. Each merge is ``((a, b), new_id)``.
    New IDs start at ``max_id + 1`` where ``max_id`` is the largest ID in
    ``seqs`` (or -1 if ``seqs`` contains no IDs).

encode(seq, merges) -> list[int]
    Apply learned merges, in training order, to a single sequence.

Semantics
---------
* Pair frequency = number of adjacent positions holding that pair, summed over
  all sequences (overlapping occurrences such as ``a a a`` count ``(a, a)``
  twice). Pairs never span sequence boundaries.
* The most frequent pair wins; ties go to the lexicographically smallest
  ``(a, b)`` tuple.
* Merging replaces non-overlapping occurrences scanned left to right
  (``a a a`` -> ``X a``).
* Training stops early if no adjacent pairs remain.

Training is incremental: identical sequences are deduplicated and weighted,
an inverted index maps each pair to the sequences containing it, and a
lazy-deletion max-heap selects the best pair, so each step only touches the
sequences that actually contain the chosen pair.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode"]


def _merge_pair(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair`` left to right."""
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
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate identical sequences; weight by multiplicity.
    weights_by_seq: Counter = Counter(tuple(int(x) for x in s) for s in seqs)
    words: List[List[int]] = [list(s) for s in weights_by_seq]
    weights: List[int] = list(weights_by_seq.values())

    max_id = max((x for w in words for x in w), default=-1)
    next_id = max_id + 1

    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, Set[int]] = defaultdict(set)
    for idx, (w, wt) in enumerate(zip(words, weights)):
        for p, c in _pair_counts(w).items():
            counts[p] += c * wt
            where[p].add(idx)

    # Max-heap on count, min on pair for ties; stale entries skipped lazily.
    heap = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: List[Merge] = []
    while len(merges) < num_merges:
        best = None
        while heap:
            neg_c, p = heapq.heappop(heap)
            if counts.get(p, 0) == -neg_c and neg_c < 0:
                best = p
                break
        if best is None:
            break  # no adjacent pairs left

        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        touched: Set[Pair] = set()
        for idx in list(where.get(best, ())):
            old = words[idx]
            new = _merge_pair(old, best, new_id)
            wt = weights[idx]
            old_pc, new_pc = _pair_counts(old), _pair_counts(new)
            for p, c in old_pc.items():
                counts[p] -= c * wt
                touched.add(p)
                if p not in new_pc:
                    where[p].discard(idx)
            for p, c in new_pc.items():
                counts[p] += c * wt
                where[p].add(idx)
                touched.add(p)
            words[idx] = new

        for p in touched:
            c = counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                counts.pop(p, None)
                where.pop(p, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    out = [int(x) for x in seq]
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge_pair(out, tuple(pair), new_id)
    return out


if __name__ == "__main__":
    # Self-check against a naive reference implementation.
    import random

    def _naive(seqs, num_merges):
        seqs = [list(s) for s in seqs]
        nid = max((x for s in seqs for x in s), default=-1) + 1
        merges = []
        for _ in range(num_merges):
            c = Counter()
            for s in seqs:
                c.update(zip(s, s[1:]))
            if not c:
                break
            top = max(c.values())
            p = min(k for k, v in c.items() if v == top)
            merges.append((p, nid))
            seqs = [_merge_pair(s, p, nid) for s in seqs]
            nid += 1
        return merges, seqs

    assert _merge_pair([1, 1, 1], (1, 1), 9) == [9, 1]
    assert train_merges([], 5) == []
    assert train_merges([[3]], 5) == []

    rng = random.Random(0)
    for _ in range(500):
        V = rng.randint(1, 5)
        data = [[rng.randrange(V) for _ in range(rng.randint(0, 12))]
                for _ in range(rng.randint(0, 8))]
        k = rng.randint(0, 15)
        got = train_merges(data, k)
        ref, ref_seqs = _naive(data, k)
        assert got == ref, (data, k, got, ref)
        assert [encode(s, got) for s in data] == ref_seqs
    print("all checks passed")
