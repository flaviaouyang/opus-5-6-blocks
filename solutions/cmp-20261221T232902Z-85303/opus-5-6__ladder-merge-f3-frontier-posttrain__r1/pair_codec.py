"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merges. Each merge is ``((a, b), new_id)``,
    in the order learned. New IDs start at ``max_id + 1`` (``max_id`` is the
    largest ID in ``seqs``, or -1 if there are none) and increase by one.

encode(seq, merges) -> list[int]
    Apply learned merges to a sequence, producing exactly what replaying the
    merges in training order would produce.

Semantics
---------
* Pair frequency is the number of adjacent positions holding that pair,
  summed over all sequences (overlapping occurrences count, so ``[7, 7, 7]``
  contributes 2 to ``(7, 7)``). This is the standard BPE count.
* Ties on frequency go to the lexicographically smallest pair ``(a, b)``.
* Applying a merge rewrites each sequence left to right, replacing
  non-overlapping occurrences: ``[7, 7, 7] -> [N, 7]``.
* Training stops early if no adjacent pairs remain, so the result may contain
  fewer than ``num_merges`` merges.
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
    """Learn up to ``num_merges`` adjacent-pair merges from ``seqs``.

    Identical sequences are deduplicated and weighted, and pair counts are
    updated incrementally: each step only revisits sequences that contain the
    chosen pair. The best pair is found with a lazily invalidated max-heap.
    """
    if isinstance(num_merges, bool) or not isinstance(num_merges, int):
        raise TypeError("num_merges must be an int")
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    weights: Counter = Counter(tuple(s) for s in seqs)
    words: List[List[int]] = [list(w) for w in weights]
    freqs: List[int] = [weights[w] for w in weights]

    max_id = max((t for w in words for t in w), default=-1)
    next_id = max_id + 1

    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, Set[int]] = defaultdict(set)  # pair -> word indices (may be stale)
    for idx, (word, f) in enumerate(zip(words, freqs)):
        for p, c in _pair_counts(word).items():
            counts[p] += c * f
            where[p].add(idx)

    # Min-heap on (-count, a, b): highest count first, then smallest pair.
    heap = [(-c, p[0], p[1]) for p, c in counts.items() if c > 0]
    heapq.heapify(heap)

    merges: List[Merge] = []
    while len(merges) < num_merges:
        best = None
        while heap:
            neg, a, b = heapq.heappop(heap)
            if counts.get((a, b), 0) == -neg and neg < 0:
                best = (a, b)
                break
        if best is None:
            break  # no adjacent pairs left

        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        touched: Set[Pair] = set()
        for idx in where.pop(best, ()):
            word, f = words[idx], freqs[idx]
            new_word = _merge_pair(word, best, new_id)
            if len(new_word) == len(word):
                continue  # stale index entry
            old_pc = _pair_counts(word)
            new_pc = _pair_counts(new_word)
            for p, c in old_pc.items():
                counts[p] -= c * f
                touched.add(p)
            for p, c in new_pc.items():
                counts[p] += c * f
                where[p].add(idx)
                touched.add(p)
            words[idx] = new_word

        counts.pop(best, None)
        touched.discard(best)
        for p in touched:
            c = counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, p[0], p[1]))
            else:
                counts.pop(p, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Encode ``seq`` with ``merges`` (as returned by :func:`train_merges`).

    Equivalent to applying each merge in order with a full left-to-right pass,
    but only does work for merges that actually occur: it repeatedly applies
    the earliest-learned pair present in the sequence. This is exact because
    a merge only creates new adjacencies involving its new ID, and any merge
    using that ID was learned later.
    """
    ranks: Dict[Pair, Tuple[int, int]] = {}
    for rank, (pair, new_id) in enumerate(merges):
        ranks.setdefault(tuple(pair), (rank, new_id))

    out = list(seq)
    while len(out) >= 2:
        best = None
        for p in zip(out, out[1:]):
            r = ranks.get(p)
            if r is not None and (best is None or r[0] < best[1][0]):
                best = (p, r)
        if best is None:
            break
        pair, (_, new_id) = best
        out = _merge_pair(out, pair, new_id)
    return out
