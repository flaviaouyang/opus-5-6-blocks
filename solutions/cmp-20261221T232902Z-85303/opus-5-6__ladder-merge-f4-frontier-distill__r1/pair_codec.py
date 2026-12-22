"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

API
---
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merge rules from ``seqs``. Each rule is
    ``((left, right), new_id)``. New IDs start at ``max_id + 1`` where
    ``max_id`` is the largest ID in the input (``-1`` if the input is empty),
    and increase by one per merge.

encode(seq, merges) -> list[int]
    Apply the learned merges, in training order, to a single sequence.

Semantics
---------
* Pair frequency counts every adjacent position in every sequence
  (overlapping occurrences such as ``a a a`` count ``(a, a)`` twice).
* Ties on frequency are broken by choosing the lexicographically smallest pair.
* A merge replaces non-overlapping occurrences scanning left to right, so
  ``a a a`` with rule ``(a, a) -> X`` becomes ``X a``.
* Training stops early if no adjacent pairs remain.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode"]


def _count_pairs(seqs: Iterable[Sequence[int]]) -> Counter:
    counts: Counter = Counter()
    for s in seqs:
        counts.update(zip(s, s[1:]))
    return counts


def _merge(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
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


def train_merges(seqs: Sequence[Sequence[int]], num_merges: int) -> List[Merge]:
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    work = [list(s) for s in seqs]
    max_id = max((x for s in work for x in s), default=-1)
    next_id = max_id + 1

    merges: List[Merge] = []
    for _ in range(num_merges):
        counts = _count_pairs(work)
        if not counts:
            break
        # Highest count first; among ties, the lexicographically smallest pair.
        pair = min(counts, key=lambda p: (-counts[p], p))
        work = [_merge(s, pair, next_id) for s in work]
        merges.append((pair, next_id))
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge(out, pair, new_id)
    return out
