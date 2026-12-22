"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Training:
  * New IDs start at ``max_id + 1`` where ``max_id`` is the largest ID in the
    training data (or 0 if the data contains no IDs at all).
  * Each step counts all adjacent pairs across all sequences, picks the most
    frequent one, and breaks ties by choosing the lexicographically smallest
    pair ``(a, b)``.
  * The chosen pair is replaced everywhere using non-overlapping,
    left-to-right merges (e.g. ``[1, 1, 1]`` with pair ``(1, 1)`` -> ``[X, 1]``).
  * Training stops early if no adjacent pairs remain.

Pair counting counts every adjacent position (so ``[1, 1, 1]`` counts ``(1, 1)``
twice), which is the standard BPE convention.

Encoding applies the learned merges in the order they were learned.
"""

from __future__ import annotations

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


def _count_pairs(seqs: Iterable[Sequence[int]]) -> Counter:
    counts: Counter = Counter()
    for s in seqs:
        counts.update(zip(s, s[1:]))
    return counts


def train_merges(seqs: Sequence[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` merges from ``seqs``.

    Returns a list of ``((a, b), new_id)`` in the order learned.
    The input sequences are not modified.
    """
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
        # Highest count first; ties -> lexicographically smallest pair.
        best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        merges.append((best, next_id))
        work = [merge_pair(s, best, next_id) for s in work]
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Encode ``seq`` by applying ``merges`` in learned order."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = merge_pair(out, pair, new_id)
    return out


if __name__ == "__main__":
    data = [[1, 2, 3, 1, 2, 3], [1, 2, 1, 2], [3, 3, 3]]
    m = train_merges(data, 4)
    print("merges:", m)
    for s in data:
        print(s, "->", encode(s, m))
