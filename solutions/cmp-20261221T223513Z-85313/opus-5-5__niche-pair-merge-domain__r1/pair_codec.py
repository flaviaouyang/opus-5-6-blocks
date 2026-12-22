"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merges. Each merge is ``((a, b), new_id)``,
    listed in the order learned. New IDs start at ``max_id + 1`` where
    ``max_id`` is the largest ID in the input (or -1 if the input is empty),
    and increase by one per merge.

encode(seq, merges) -> list[int]
    Apply learned merges to a new sequence, reproducing exactly what training
    would have done to it.

Semantics
---------
* Pair frequency counts every adjacent position, so ``[7, 7, 7]`` contributes
  2 occurrences of ``(7, 7)`` (standard BPE counting).
* Ties on frequency are broken by the lexicographically smallest pair
  (tuple comparison on ``(a, b)``).
* Merging replaces non-overlapping occurrences scanned left to right, so
  ``[7, 7, 7]`` with merge ``(7, 7) -> 9`` becomes ``[9, 7]``.
* Training stops early if no adjacent pair remains (all sequences length <= 1).
* Pairs never span sequence boundaries.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode", "apply_merge"]


def apply_merge(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair`` (left to right) with ``new_id``."""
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


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Uses incremental pair-count maintenance: identical sequences are
    deduplicated with a multiplicity, an inverted index maps each pair to the
    sequences containing it, and a lazy max-heap ordered by
    ``(-count, pair)`` selects the next merge. Only sequences that contain the
    chosen pair are re-scanned per step.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate identical sequences; weight by multiplicity.
    multiplicity: Counter = Counter(tuple(int(x) for x in s) for s in seqs)
    words: List[List[int]] = [list(w) for w in multiplicity]
    weights: List[int] = [multiplicity[w] for w in multiplicity]

    max_id = max((max(w) for w in words if w), default=-1)
    next_id = max_id + 1

    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, set] = defaultdict(set)
    for idx, (w, wt) in enumerate(zip(words, weights)):
        for p in zip(w, w[1:]):
            counts[p] += wt
            where[p].add(idx)

    heap: List[Tuple[int, Pair]] = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: List[Merge] = []
    while len(merges) < num_merges:
        # Pop until we find an entry that reflects the current count.
        best = None
        while heap:
            neg_c, p = heapq.heappop(heap)
            c = counts.get(p, 0)
            if c > 0 and c == -neg_c:
                best = p
                break
        if best is None:
            break  # no adjacent pairs left

        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        changed: Dict[Pair, int] = {}
        for idx in where.pop(best, ()):
            w, wt = words[idx], weights[idx]
            new_w = apply_merge(w, best, new_id)
            if len(new_w) == len(w):
                continue  # stale index entry
            for p in zip(w, w[1:]):
                counts[p] -= wt
                changed[p] = counts[p]
            for p in zip(new_w, new_w[1:]):
                counts[p] += wt
                changed[p] = counts[p]
                where[p].add(idx)
            words[idx] = new_w

        counts.pop(best, None)
        changed.pop(best, None)
        for p, c in changed.items():
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                counts.pop(p, None)
                where.pop(p, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Encode ``seq`` by applying ``merges`` in learned order.

    Equivalent to applying every merge sequentially, but only touches merges
    whose pair is actually present: at each step it applies the lowest-rank
    pair present in the sequence. This is exact because a merge's output ID
    cannot appear in any pair of lower rank, so merges skipped as absent can
    never become applicable later.
    """
    ranks: Dict[Pair, Tuple[int, int]] = {
        pair: (rank, new_id) for rank, (pair, new_id) in enumerate(merges)
    }
    out = [int(x) for x in seq]
    while len(out) >= 2:
        best = None
        for p in zip(out, out[1:]):
            r = ranks.get(p)
            if r is not None and (best is None or r[0] < best[1][0]):
                best = (p, r)
        if best is None:
            break
        out = apply_merge(out, best[0], best[1][1])
    return out
