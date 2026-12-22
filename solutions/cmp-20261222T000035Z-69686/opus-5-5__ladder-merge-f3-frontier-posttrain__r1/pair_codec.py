"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merges. Each merge is ``((a, b), new_id)``.
encode(seq, merges) -> list[int]
    Apply learned merges, in order, to a single sequence.

Semantics
---------
* Pair frequency is the number of adjacent positions ``i`` where
  ``(seq[i], seq[i+1]) == pair``, summed over all sequences. Overlapping
  occurrences count (``[7, 7, 7]`` contributes 2 to ``(7, 7)``), matching
  standard BPE. Pairs never span sequence boundaries.
* Ties in frequency are broken by choosing the lexicographically smallest
  pair ``(a, b)``.
* New IDs start at ``max_id + 1`` where ``max_id`` is the largest token in
  the training data (or ``-1`` if there are no tokens, so IDs start at 0),
  and increase by one per merge.
* A merge rewrites every sequence by scanning left to right and replacing
  each non-overlapping occurrence of the pair (``[7, 7, 7]`` -> ``[N, 7]``).
* Training stops early if no adjacent pair remains.

Training is incremental: identical sequences are deduplicated and weighted,
pair counts are updated only for sequences containing the merged pair, and
the best pair is found with a lazily-invalidated heap. Cost per merge is
proportional to the size of the affected sequences, not the whole corpus.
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
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Returns a list of ``((a, b), new_id)`` in the order they were learned.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate identical sequences; each unique sequence carries a weight.
    weights_by_seq: Counter = Counter()
    for s in seqs:
        t = tuple(int(x) for x in s)
        if t:
            weights_by_seq[t] += 1

    max_id = max((max(t) for t in weights_by_seq), default=-1)
    words: List[List[int]] = [list(t) for t in weights_by_seq]
    weights: List[int] = list(weights_by_seq.values())

    # Global pair counts and an index pair -> word indices (may hold stale
    # entries; those are filtered when used).
    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, Set[int]] = defaultdict(set)
    for wi, w in enumerate(words):
        wt = weights[wi]
        for p, c in _pair_counts(w).items():
            counts[p] += c * wt
            where[p].add(wi)

    # Max-heap on count, min on pair for ties: (-count, pair).
    heap = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: List[Merge] = []
    next_id = max_id + 1

    while len(merges) < num_merges:
        # Pop until we find an entry that reflects the current count.
        best = None
        while heap:
            negc, p = heapq.heappop(heap)
            c = counts.get(p, 0)
            if c > 0 and c == -negc:
                best = p
                break
        if best is None:
            break  # no pairs left

        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        changed: Set[Pair] = set()
        for wi in list(where.pop(best, ())):
            w = words[wi]
            old = _pair_counts(w)
            if best not in old:
                continue  # stale index entry
            new_w = _merge_pair(w, best, new_id)
            new = _pair_counts(new_w)
            words[wi] = new_w
            wt = weights[wi]
            for p in old.keys() | new.keys():
                d = new.get(p, 0) - old.get(p, 0)
                if d:
                    counts[p] += d * wt
                    changed.add(p)
                    if new.get(p, 0):
                        where[p].add(wi)

        counts.pop(best, None)
        changed.discard(best)
        for p in changed:
            c = counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                del counts[p]
                where.pop(p, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply ``merges`` to ``seq`` in the order they were learned.

    Equivalent to applying each merge in sequence (left-to-right,
    non-overlapping), but skips merges whose pair is absent.
    """
    out = [int(x) for x in seq]
    if len(out) < 2 or not merges:
        return out
    rank = {pair: i for i, (pair, _) in enumerate(merges)}
    i = 0  # index into merges; only ever move forward
    while len(out) >= 2:
        # Lowest-ranked pair present at or after the current merge index.
        # Pairs ranked below ``i`` cannot reappear: merge i only introduces
        # its own new ID, which no earlier merge references.
        best_rank = None
        for p in zip(out, out[1:]):
            r = rank.get(p)
            if r is not None and r >= i and (best_rank is None or r < best_rank):
                best_rank = r
        if best_rank is None:
            break
        pair, new_id = merges[best_rank]
        out = _merge_pair(out, pair, new_id)
        i = best_rank + 1
    return out
