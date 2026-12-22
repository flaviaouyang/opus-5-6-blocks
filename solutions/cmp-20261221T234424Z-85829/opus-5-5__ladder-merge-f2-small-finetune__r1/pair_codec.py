"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

API
---
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merge rules. Each rule is ``((a, b), new_id)``.
encode(seq, merges) -> list[int]
    Apply learned merge rules, in training order, to a single sequence.

Semantics
---------
* New IDs start at ``max_id + 1`` where ``max_id`` is the largest token in the
  training data (or -1 if the data is empty, so IDs start at 0).
* Pair frequency counts every adjacent position across all sequences (so
  ``[5, 5, 5]`` contributes 2 occurrences of ``(5, 5)``).
* Ties on frequency are broken by the lexicographically smallest pair.
* A merge is applied left-to-right, non-overlapping: ``[5, 5, 5]`` merged on
  ``(5, 5)`` -> ``[X, 5]``.
* Training stops early if no adjacent pairs remain.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode"]


def _merge_pair(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair`` in ``seq``, scanning left to right."""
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


def _count_pairs(seqs: Iterable[Sequence[int]]) -> Counter:
    counts: Counter = Counter()
    for s in seqs:
        counts.update(zip(s, s[1:]))
    return counts


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` merge rules from ``seqs``.

    Returns a list of ``((a, b), new_id)`` in the order they were learned.
    The input sequences are not modified.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    work: List[List[int]] = [list(s) for s in seqs]
    max_id = max((t for s in work for t in s), default=-1)
    next_id = max_id + 1

    merges: List[Merge] = []
    counts = _count_pairs(work)
    for _ in range(num_merges):
        if not counts:
            break
        # Highest count first; among equal counts, smallest pair.
        best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        a, b = best
        for idx, s in enumerate(work):
            # Cheap membership check before rewriting the sequence.
            if not any(s[i] == a and s[i + 1] == b for i in range(len(s) - 1)):
                continue
            # Incrementally update pair counts for this sequence only.
            counts.subtract(zip(s, s[1:]))
            merged = _merge_pair(s, best, new_id)
            counts.update(zip(merged, merged[1:]))
            work[idx] = merged
        # Drop zero/negative entries so they are never selected.
        counts = +counts

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply ``merges`` (in order) to ``seq`` and return the encoded token list."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge_pair(out, tuple(pair), new_id)
    return out
