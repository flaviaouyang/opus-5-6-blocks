"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merge rules. Each rule is ``((a, b), new_id)``,
    in the order learned. New IDs start at ``max_id + 1`` where ``max_id`` is
    the largest ID in the training data (or -1 if the data is empty).

encode(seq, merges) -> list[int]
    Apply the learned rules, in order, to a single sequence.

Conventions
-----------
* Pair frequency counts every adjacent occurrence across all sequences
  (so ``[7, 7, 7]`` contributes 2 to the count of ``(7, 7)``), as in
  standard BPE. Pairs never span sequence boundaries.
* Ties on frequency are broken by the lexicographically smallest pair.
* Merging is greedy, left-to-right, non-overlapping: ``[7, 7, 7]`` with rule
  ``(7, 7) -> 9`` becomes ``[9, 7]``.
* Training stops early if no adjacent pairs remain.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode"]


def _merge_pair(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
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


def _count_pairs(seqs: Iterable[Sequence[int]]) -> Counter:
    counts: Counter = Counter()
    for s in seqs:
        counts.update(zip(s, s[1:]))
    return counts


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` merge rules from ``seqs``."""
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    work = [list(s) for s in seqs]
    for s in work:
        for x in s:
            if not isinstance(x, int) or isinstance(x, bool):
                raise TypeError(f"sequence elements must be int, got {x!r}")

    max_id = max((x for s in work for x in s), default=-1)
    next_id = max_id + 1
    merges: List[Merge] = []

    for _ in range(num_merges):
        counts = _count_pairs(work)
        if not counts:
            break
        # Highest count first; among equal counts, smallest pair.
        best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        merges.append((best, next_id))
        work = [_merge_pair(s, best, next_id) if len(s) > 1 else s for s in work]
        next_id += 1

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Encode ``seq`` by applying ``merges`` in the order they were learned."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge_pair(out, pair, new_id)
    return out


if __name__ == "__main__":
    data = [[1, 2, 3, 1, 2], [1, 2, 1, 2, 3], [7, 7, 7]]
    m = train_merges(data, 4)
    print("merges:", m)
    for s in data:
        print(s, "->", encode(s, m))
