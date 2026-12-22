"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Semantics
---------
* Pair frequency is the number of adjacent positions ``(s[i], s[i+1])`` across
  all sequences (overlapping occurrences counted, as in standard BPE).
* The most frequent pair is chosen at each step; ties are broken by picking the
  lexicographically smallest pair ``(a, b)``.
* New IDs start at ``max_id + 1`` (``max_id`` = largest ID in the training
  data) and increase by one per merge.
* A merge is applied to every sequence by scanning left to right and replacing
  non-overlapping occurrences, so ``[x, x, x]`` with merge ``(x, x) -> y``
  becomes ``[y, x]``.
* Training stops early if no adjacent pairs remain.

``encode(seq, merges)`` reproduces exactly what training would have done to
``seq``: it is equivalent to applying every merge in training order.

Public API
----------
``train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]``
``encode(seq, merges) -> list[int]``
"""

from __future__ import annotations

import heapq
from collections import Counter
from typing import Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode", "merge_pair"]


def merge_pair(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair`` in ``seq``, left to right."""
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


def _pair_counter(seq: Sequence[int]) -> Counter:
    return Counter(zip(seq, seq[1:]))


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` merges from ``seqs``.

    Returns a list of ``((a, b), new_id)`` in the order they were learned.

    Implementation: identical sequences are deduplicated and weighted, pair
    counts are updated incrementally (only sequences containing the merged
    pair are touched), and the best pair is found via a max-heap with lazy
    invalidation keyed on ``(-count, pair)`` so ties resolve to the
    lexicographically smallest pair.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    seq_freq: Counter = Counter(tuple(int(t) for t in s) for s in seqs)
    words: List[List[int]] = [list(s) for s in seq_freq]
    freqs: List[int] = list(seq_freq.values())

    max_id = max((max(w) for w in words if w), default=None)
    if max_id is None or num_merges == 0:
        return []

    pair_counts: Counter = Counter()
    where: dict = {}  # pair -> set of word indices that (may) contain it
    for idx, (w, f) in enumerate(zip(words, freqs)):
        for p in zip(w, w[1:]):
            pair_counts[p] += f
            where.setdefault(p, set()).add(idx)

    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: List[Merge] = []
    next_id = max_id + 1

    while len(merges) < num_merges:
        # Pop until we find an entry that reflects the current count.
        best = None
        while heap:
            neg_c, p = heapq.heappop(heap)
            c = pair_counts.get(p, 0)
            if c > 0 and c == -neg_c:
                best = p
                break
        if best is None:
            break  # no adjacent pairs left

        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        changed = set()
        for idx in where.pop(best, ()):
            w = words[idx]
            old = _pair_counter(w)
            if best not in old:
                continue  # stale index entry
            new_w = merge_pair(w, best, new_id)
            new = _pair_counter(new_w)
            words[idx] = new_w
            f = freqs[idx]
            for p in old.keys() | new.keys():
                d = new.get(p, 0) - old.get(p, 0)
                if d:
                    pair_counts[p] += d * f
                    changed.add(p)
                if p in new and p != best:
                    where.setdefault(p, set()).add(idx)

        for p in changed:
            c = pair_counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                del pair_counts[p]
                where.pop(p, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply ``merges`` (in learned order) to ``seq``.

    Rather than scanning once per merge, repeatedly merge the lowest-ranked
    pair present. This is equivalent to sequential application: a merge
    absent from the sequence is a no-op, and any pair created by merge ``r``
    contains ID ``new_id_r`` and so can only match merges of rank > ``r``.
    """
    rank = {}
    for r, (pair, new_id) in enumerate(merges):
        pair = (int(pair[0]), int(pair[1]))
        rank.setdefault(pair, (r, new_id))  # first occurrence wins, as in sequential order
    out = [int(t) for t in seq]
    while len(out) > 1:
        best = None
        for p in zip(out, out[1:]):
            info = rank.get(p)
            if info is not None and (best is None or info[0] < best[1][0]):
                best = (p, info)
        if best is None:
            break
        pair, (_, new_id) = best
        out = merge_pair(out, pair, new_id)
    return out
