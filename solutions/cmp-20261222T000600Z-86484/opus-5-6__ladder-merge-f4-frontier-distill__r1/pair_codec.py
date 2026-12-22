"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merges. Each entry is ``((left, right), new_id)``,
    in the order the merges were learned. New IDs start at ``max_id + 1`` where
    ``max_id`` is the largest ID in ``seqs`` (or -1 if ``seqs`` holds no IDs).

encode(seq, merges) -> list[int]
    Apply learned merges to a sequence. Encoding a training sequence gives the
    same result as the merged form that training produced.

Rules
-----
* Pair frequency counts every adjacent position, so overlapping pairs count
  separately: ``[7, 7, 7]`` holds ``(7, 7)`` twice.
* If several pairs share the highest count, the lexicographically smallest
  ``(left, right)`` tuple wins.
* A merge rewrites each sequence left to right without overlap:
  ``[7, 7, 7]`` with ``(7, 7) -> 9`` becomes ``[9, 7]``.
* Training stops early once no adjacent pairs are left.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode"]


def _merge_pair(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair``, scanning left to right."""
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


def _pairs(seq: Sequence[int]) -> Iterable[Pair]:
    return zip(seq, seq[1:])


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Returns a list of ``((left, right), new_id)`` in learning order.
    """
    if isinstance(num_merges, bool) or not isinstance(num_merges, int):
        raise TypeError("num_merges must be an int")
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Identical sequences are stored once, with a multiplicity.
    multiplicity: Counter = Counter()
    for s in seqs:
        t = tuple(s)
        for x in t:
            if isinstance(x, bool) or not isinstance(x, int):
                raise TypeError(f"sequence elements must be ints, got {x!r}")
        multiplicity[t] += 1

    words: List[List[int]] = [list(t) for t in multiplicity]
    freqs: List[int] = list(multiplicity.values())

    max_id = max((x for w in words for x in w), default=-1)
    next_id = max_id + 1

    # Pair counts, plus an index from each pair to the words that contain it.
    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, Set[int]] = defaultdict(set)
    for wi, (w, f) in enumerate(zip(words, freqs)):
        for p in _pairs(w):
            counts[p] += f
            where[p].add(wi)

    # Max-heap keyed on (-count, pair): the smallest pair wins ties. Entries
    # whose count is stale are dropped when popped. Every count change pushes
    # a new entry, so the current count of each live pair is always present.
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

        changed: Set[Pair] = set()
        for wi in list(where.get(best, ())):
            w, f = words[wi], freqs[wi]
            # Remove the word's old pairs, merge, then add its new pairs. This
            # is simple and stays correct for overlapping runs such as (a, a).
            for p in _pairs(w):
                counts[p] -= f
                where[p].discard(wi)
                changed.add(p)
            w = _merge_pair(w, best, new_id)
            words[wi] = w
            for p in _pairs(w):
                counts[p] += f
                where[p].add(wi)
                changed.add(p)

        for p in changed:
            c = counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                counts.pop(p, None)
                where.pop(p, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply ``merges`` (from :func:`train_merges`) to ``seq``.

    At each step this merges the earliest-learned pair that is present. A merge
    only creates pairs that contain its new ID, and that ID did not exist
    before the merge, so every new pair ranks later. That makes this the same
    as applying every merge in learning order, which is what training does.
    """
    rank: Dict[Pair, Tuple[int, int]] = {}
    for r, (pair, new_id) in enumerate(merges):
        pair = (pair[0], pair[1])
        if pair not in rank:  # if a pair repeats, the first entry wins
            rank[pair] = (r, new_id)

    out = list(seq)
    while len(out) >= 2:
        best = None
        best_rank = None
        for p in _pairs(out):
            info = rank.get(p)
            if info is not None and (best_rank is None or info[0] < best_rank):
                best, best_rank = p, info[0]
        if best is None:
            break
        out = _merge_pair(out, best, rank[best][1])
    return out
