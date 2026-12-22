"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

API
---
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merges. Each entry is ``((a, b), new_id)``,
    in the order learned. New IDs start at ``max_id + 1`` where ``max_id``
    is the largest token in ``seqs`` and increase by one per merge.

encode(seq, merges) -> list[int]
    Apply learned merges to a new sequence, producing exactly the result
    that sequential application of every merge (in learned order) gives.

Semantics
---------
* Pair frequency counts every adjacent position across all sequences
  (so ``[7, 7, 7]`` contributes 2 to the count of ``(7, 7)``), as in standard
  BPE. Counts never cross sequence boundaries.
* Ties on frequency are broken by the lexicographically smallest pair
  ``(a, b)``.
* A merge rewrites each sequence left to right, replacing non-overlapping
  occurrences: ``[7, 7, 7]`` with merge ``(7, 7) -> 9`` becomes ``[9, 7]``.
* Training stops early if no adjacent pairs remain.

Implementation: identical sequences are deduplicated and weighted; pair
counts are maintained incrementally with an inverted index (pair -> sequences
containing it) and a lazy max-heap, so each merge only touches the sequences
that actually contain the chosen pair.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode"]


def _merge_seq(seq: Sequence[int], a: int, b: int, new_id: int) -> List[int]:
    """Replace non-overlapping (a, b) occurrences left to right."""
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
    multiplicity: Counter = Counter(tuple(int(t) for t in s) for s in seqs)
    words: List[List[int]] = [list(w) for w in multiplicity]
    weights: List[int] = list(multiplicity.values())

    tokens = [t for w in words for t in w]
    if not tokens or num_merges == 0:
        return []
    next_id = max(tokens) + 1

    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, Set[int]] = defaultdict(set)
    for wi, w in enumerate(words):
        wt = weights[wi]
        for p, c in _pair_counts(w).items():
            counts[p] += c * wt
            where[p].add(wi)

    # Max-heap on count, min on pair: key (-count, a, b). Lazy invalidation.
    heap = [(-c, p[0], p[1]) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: List[Merge] = []
    while len(merges) < num_merges:
        best = None
        while heap:
            negc, a, b = heapq.heappop(heap)
            cur = counts.get((a, b), 0)
            if cur > 0 and cur == -negc:
                best = (a, b)
                break
        if best is None:
            break  # no pairs left

        a, b = best
        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        touched: Set[Pair] = set()
        for wi in where.pop(best, ()):
            w = words[wi]
            old = _pair_counts(w)
            if best not in old:  # stale index entry
                continue
            new_w = _merge_seq(w, a, b, new_id)
            words[wi] = new_w
            new = _pair_counts(new_w)
            wt = weights[wi]
            for p in old.keys() | new.keys():
                d = new.get(p, 0) - old.get(p, 0)
                if d:
                    counts[p] += d * wt
                    touched.add(p)
                if p in new and p != best:
                    where[p].add(wi)
                # Pairs that vanished from this word leave stale index
                # entries; they are filtered by the check above.

        counts.pop(best, None)
        touched.discard(best)
        for p in touched:
            c = counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p[0], p[1]))
            else:
                del counts[p]
                where.pop(p, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply merges to ``seq``; equivalent to applying each merge in order.

    Uses rank-priority merging: repeatedly apply the lowest-rank merge present.
    This matches sequential application because a merge only creates pairs
    involving its new ID, and any merge using that ID has a higher rank.
    """
    rank: Dict[Pair, Tuple[int, int]] = {}
    for r, (pair, new_id) in enumerate(merges):
        pair = (int(pair[0]), int(pair[1]))
        if pair not in rank:
            rank[pair] = (r, int(new_id))

    out = [int(t) for t in seq]
    while len(out) > 1:
        best = None
        for p in zip(out, out[1:]):
            info = rank.get(p)
            if info is not None and (best is None or info[0] < best[1][0]):
                best = (p, info)
        if best is None:
            break
        (a, b), (_, new_id) = best
        out = _merge_seq(out, a, b, new_id)
    return out
