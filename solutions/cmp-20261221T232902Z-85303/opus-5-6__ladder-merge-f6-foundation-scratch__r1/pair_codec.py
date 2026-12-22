"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Training
--------
``train_merges(seqs, num_merges)`` repeatedly:

1. counts every adjacent pair ``(a, b)`` across all sequences (each adjacent
   position counts once, so a run ``x x x`` contributes 2 to ``(x, x)``);
2. picks the most frequent pair, breaking ties by the lexicographically
   smallest ``(a, b)``;
3. assigns it the next unused ID (the first merge gets ``max_id + 1``, where
   ``max_id`` is the largest token in the input);
4. replaces every non-overlapping occurrence, scanning left to right.

Training stops early if no adjacent pairs remain.

Encoding
--------
``encode(seq, merges)`` applies the learned merges in training order, so
encoding a training sequence reproduces exactly the sequence training ended
with.

Merges are returned as an ordered list of ``((a, b), new_id)`` tuples.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Iterable, Sequence

Pair = tuple[int, int]
Merge = tuple[Pair, int]

__all__ = ["train_merges", "encode"]


def _merge_seq(seq: Sequence[int], pair: Pair, new_id: int) -> list[int]:
    """Replace non-overlapping occurrences of ``pair`` left to right."""
    a, b = pair
    out: list[int] = []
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


def _check_tokens(seq: Iterable[int]) -> tuple[int, ...]:
    toks = tuple(seq)
    for t in toks:
        if not isinstance(t, int) or isinstance(t, bool):
            raise TypeError(f"tokens must be ints, got {t!r}")
    return toks


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> list[Merge]:
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Returns an ordered list of ``((a, b), new_id)``. Fewer than ``num_merges``
    entries are returned if the sequences run out of adjacent pairs.
    """
    if not isinstance(num_merges, int) or num_merges < 0:
        raise ValueError("num_merges must be a non-negative int")

    # Identical sequences are merged identically, so train on unique
    # sequences weighted by multiplicity.
    weights = Counter(_check_tokens(s) for s in seqs)
    words: list[list[int]] = [list(w) for w in weights]
    freqs: list[int] = list(weights.values())

    max_id = max((t for w in words for t in w), default=None)
    if max_id is None or num_merges == 0:
        return []

    counts: dict[Pair, int] = defaultdict(int)       # pair -> weighted count
    where: dict[Pair, set[int]] = defaultdict(set)   # pair -> word indices (may be stale)
    for idx, (w, f) in enumerate(zip(words, freqs)):
        for p, c in _pair_counts(w).items():
            counts[p] += c * f
            where[p].add(idx)

    # Max-heap on count, min on pair for ties; stale entries skipped lazily.
    heap = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: list[Merge] = []
    next_id = max_id + 1
    while len(merges) < num_merges:
        while heap and counts.get(heap[0][1], 0) != -heap[0][0]:
            heapq.heappop(heap)
        if not heap:
            break
        _, pair = heapq.heappop(heap)

        new_id = next_id
        next_id += 1
        merges.append((pair, new_id))

        touched: set[Pair] = set()
        for idx in where.pop(pair, ()):
            old_w = words[idx]
            new_w = _merge_seq(old_w, pair, new_id)
            if len(new_w) == len(old_w):
                continue  # stale index entry
            f = freqs[idx]
            for q, c in _pair_counts(old_w).items():
                counts[q] -= c * f
                touched.add(q)
            for q, c in _pair_counts(new_w).items():
                counts[q] += c * f
                where[q].add(idx)
                touched.add(q)
            words[idx] = new_w

        for q in touched:
            c = counts[q]
            if c > 0:
                heapq.heappush(heap, (-c, q))
            else:
                del counts[q]
                where.pop(q, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> list[int]:
    """Encode ``seq`` by applying ``merges`` in training order.

    At each step the present pair with the earliest merge rank is merged.
    This is equivalent to applying every merge in order (a merge can only
    create pairs containing its new ID, which only later merges reference)
    but skips merges whose pair never appears.
    """
    ids = list(_check_tokens(seq))
    ranks = {pair: (rank, new_id) for rank, (pair, new_id) in enumerate(merges)}
    while len(ids) >= 2:
        best = None
        for p in zip(ids, ids[1:]):
            r = ranks.get(p)
            if r is not None and (best is None or r < best[1]):
                best = (p, r)
        if best is None:
            break
        pair, (_, new_id) = best
        ids = _merge_seq(ids, pair, new_id)
    return ids
