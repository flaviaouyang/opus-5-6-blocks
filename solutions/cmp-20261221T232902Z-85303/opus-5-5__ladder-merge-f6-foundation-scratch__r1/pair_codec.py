"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Semantics
---------
* Pair frequency = number of adjacent occurrences across all sequences,
  counting overlapping occurrences (``[a, a, a]`` contributes 2 to ``(a, a)``).
* The most frequent pair is chosen each step; ties go to the
  lexicographically smallest ``(left, right)`` tuple.
* New IDs start at ``max_id + 1`` where ``max_id`` is the largest ID present
  in the input (``-1`` for an empty corpus, so IDs start at 0).
* Each merge is applied to every sequence left-to-right, non-overlapping
  (``[a, a, a]`` -> ``[X, a]``).
* Training stops early if no adjacent pairs remain.

``train_merges`` returns an ordered list of ``((left, right), new_id)``.
``encode`` applies those merges in the same order, giving output identical to
what training produced for the same sequence.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

Pair = Tuple[int, int]
Merges = List[Tuple[Pair, int]]

__all__ = ["train_merges", "encode"]


def _merge_seq(seq: List[int], pair: Pair, new_id: int) -> List[int]:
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


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> Merges:
    """Learn up to ``num_merges`` merges from ``seqs``.

    Identical sequences are deduplicated and weighted, and pair counts are
    updated incrementally (only sequences containing the merged pair are
    touched), so cost per merge scales with the pair's occurrences rather than
    the corpus size.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    weights = Counter(tuple(int(t) for t in s) for s in seqs)
    words: List[List[int]] = [list(w) for w in weights]
    freqs: List[int] = [weights[w] for w in weights]

    max_id = max((t for w in words for t in w), default=-1)
    next_id = max_id + 1

    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, Set[int]] = defaultdict(set)  # may hold stale entries
    for wi, w in enumerate(words):
        f = freqs[wi]
        for p, c in _pair_counts(w).items():
            counts[p] += c * f
            where[p].add(wi)

    heap = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: Merges = []
    while len(merges) < num_merges:
        # Pop until we find an entry matching the current count (lazy deletion).
        best = None
        while heap:
            negc, p = heapq.heappop(heap)
            if counts.get(p, 0) == -negc and negc < 0:
                best = p
                break
        if best is None:
            break

        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        touched: Set[Pair] = set()
        for wi in where.pop(best, ()):
            w = words[wi]
            old = _pair_counts(w)
            if best not in old:
                continue  # stale index entry
            new_w = _merge_seq(w, best, new_id)
            new = _pair_counts(new_w)
            words[wi] = new_w
            f = freqs[wi]
            for p in old.keys() | new.keys():
                d = new.get(p, 0) - old.get(p, 0)
                if d:
                    counts[p] += d * f
                    touched.add(p)
                    if counts[p] == 0:
                        del counts[p]
                if p in new:
                    where[p].add(wi)

        for p in touched:
            c = counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, p))

    return merges


def encode(seq: Sequence[int], merges: Merges) -> List[int]:
    """Apply learned ``merges`` (in training order) to ``seq``.

    Equivalent to applying every merge in order, but skips merges whose pair is
    absent: a merge's pair can only contain IDs created by earlier merges, so
    repeatedly applying the lowest-ranked pair present yields the same result.
    """
    rank = {pair: (i, new_id) for i, (pair, new_id) in enumerate(merges)}
    out = [int(t) for t in seq]
    while len(out) > 1:
        best = None
        for p in set(zip(out, out[1:])):
            r = rank.get(p)
            if r is not None and (best is None or r[0] < best[1][0]):
                best = (p, r)
        if best is None:
            break
        out = _merge_seq(out, best[0], best[1][1])
    return out
