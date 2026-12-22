"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merges. Each entry is ``((left, right), new_id)``
    in the order the merges were learned. New IDs start at ``max_id + 1``, where
    ``max_id`` is the largest token in ``seqs``, and increase by one per merge.

encode(seq, merges) -> list[int]
    Apply learned merges to a sequence, reproducing exactly what training did.

Semantics
---------
* Pair frequency counts every adjacent position across all sequences
  (so ``[7, 7, 7]`` contributes 2 to the count of ``(7, 7)``). Pairs never span
  sequence boundaries.
* Ties on frequency are broken by the lexicographically smallest ``(left, right)``.
* Applying a merge replaces non-overlapping occurrences scanned left to right
  (``[7, 7, 7]`` -> ``[N, 7]``).
* Training stops early if no adjacent pair remains.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode"]


def _merge_seq(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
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

    # Deduplicate identical sequences; work on unique ones weighted by frequency.
    seq_freq = Counter(tuple(int(t) for t in s) for s in seqs)
    words: List[List[int]] = [list(w) for w in seq_freq]
    freqs: List[int] = [seq_freq[w] for w in seq_freq]

    max_id = max((t for w in words for t in w), default=-1)
    next_id = max_id + 1

    # Global pair counts and inverted index pair -> words containing it.
    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, set] = defaultdict(set)
    for wi, w in enumerate(words):
        for p, c in _pair_counts(w).items():
            counts[p] += c * freqs[wi]
            where[p].add(wi)

    # Max-heap on count, min on pair for tie-breaking; lazy invalidation.
    heap = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: List[Merge] = []
    while len(merges) < num_merges:
        best = None
        while heap:
            neg_c, p = heapq.heappop(heap)
            if counts.get(p, 0) == -neg_c and -neg_c > 0:
                best = p
                break
        if best is None:
            break  # no adjacent pairs left

        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        changed: Dict[Pair, int] = {}
        for wi in list(where.get(best, ())):
            w, f = words[wi], freqs[wi]
            old_pc = _pair_counts(w)
            new_w = _merge_seq(w, best, new_id)
            new_pc = _pair_counts(new_w)
            words[wi] = new_w
            for p, c in old_pc.items():
                counts[p] -= c * f
                changed[p] = counts[p]
                if p not in new_pc:
                    where[p].discard(wi)
            for p, c in new_pc.items():
                counts[p] += c * f
                changed[p] = counts[p]
                where[p].add(wi)

        for p, c in changed.items():
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                counts.pop(p, None)
                where.pop(p, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply ``merges`` to ``seq``.

    Equivalent to replaying every merge in training order, but only touches
    merges whose pair is actually present: at each step the lowest-rank pair in
    the sequence is merged. A merge can only create pairs of strictly higher
    rank (they include the new ID), so this matches sequential replay exactly.
    """
    ranks: Dict[Pair, Tuple[int, int]] = {}
    for rank, (pair, new_id) in enumerate(merges):
        ranks.setdefault(tuple(pair), (rank, new_id))

    out = [int(t) for t in seq]
    while len(out) >= 2:
        best = None
        for p in zip(out, out[1:]):
            r = ranks.get(p)
            if r is not None and (best is None or r[0] < best[1][0]):
                best = (p, r)
        if best is None:
            break
        pair, (_, new_id) = best
        out = _merge_seq(out, pair, new_id)
    return out
