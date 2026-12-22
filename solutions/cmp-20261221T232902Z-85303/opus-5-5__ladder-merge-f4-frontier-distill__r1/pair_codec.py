"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

API
---
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merge rules. Each rule is ``((left, right), new_id)``.
    New IDs are assigned consecutively starting at ``max_id + 1``, where ``max_id``
    is the largest integer in ``seqs`` (or -1 if ``seqs`` holds no tokens).

encode(seq, merges) -> list[int]
    Apply the learned merge rules, in training order, to a single sequence.

Semantics
---------
* Pair frequency counts every adjacent position, so ``[7, 7, 7]`` contributes a
  count of 2 for ``(7, 7)``. (Applying that merge still yields ``[new, 7]``.)
* Ties in frequency are broken by choosing the lexicographically smallest pair,
  i.e. smallest ``left``, then smallest ``right``.
* A merge is applied left-to-right and non-overlapping: after replacing a pair,
  scanning resumes immediately after it.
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
    max_id = max((t for s in work for t in s), default=-1)
    next_id = max_id + 1

    merges: List[Merge] = []
    for _ in range(num_merges):
        counts = _count_pairs(work)
        if not counts:
            break
        # Highest count; ties -> lexicographically smallest pair.
        pair = min(counts, key=lambda p: (-counts[p], p))
        work = [_merge(s, pair, next_id) if len(s) > 1 else s for s in work]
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


if __name__ == "__main__":
    data = [[1, 2, 3, 1, 2], [1, 2, 1, 2, 3], [7, 7, 7]]
    m = train_merges(data, 4)
    print("merges:", m)
    for s in data:
        print(s, "->", encode(s, m))
