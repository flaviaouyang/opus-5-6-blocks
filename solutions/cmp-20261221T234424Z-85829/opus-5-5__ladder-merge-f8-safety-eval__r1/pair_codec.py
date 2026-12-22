"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

API
---
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merge rules from ``seqs``. Each rule is
    ``((a, b), new_id)``, in the order they were learned.

encode(seq, merges) -> list[int]
    Apply learned merge rules, in order, to a single sequence.

Semantics
---------
* New IDs start at ``max_id + 1``, where ``max_id`` is the largest token in
  the training data (``-1`` if the data is empty, so IDs start at 0), and
  increase by one per merge.
* Pair frequency is the count of every adjacent position across all
  sequences (so ``[5, 5, 5]`` counts the pair ``(5, 5)`` twice), as in
  standard BPE.
* Ties in frequency are broken by choosing the lexicographically smallest
  pair, i.e. smallest ``a``, then smallest ``b``.
* Each merge replaces non-overlapping occurrences scanning left to right:
  ``[5, 5, 5]`` with rule ``(5, 5) -> 9`` becomes ``[9, 5]``.
* Training stops early if no adjacent pairs remain.
"""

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


def _apply_merge(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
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


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> List[Merge]:
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")
    work = [list(s) for s in seqs]
    for s in work:
        for t in s:
            if not isinstance(t, int):
                raise TypeError(f"tokens must be ints, got {type(t).__name__}")
    max_id = max((t for s in work for t in s), default=-1)
    next_id = max_id + 1

    merges: List[Merge] = []
    for _ in range(num_merges):
        counts = _count_pairs(work)
        if not counts:
            break
        # Highest count first; ties -> lexicographically smallest pair.
        best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        merges.append((best, next_id))
        work = [_apply_merge(s, best, next_id) for s in work]
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Iterable[Merge]) -> List[int]:
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _apply_merge(out, tuple(pair), new_id)
    return out


if __name__ == "__main__":
    data = [[1, 2, 3, 1, 2], [1, 2, 1, 2, 3], [5, 5, 5]]
    m = train_merges(data, 3)
    print("merges:", m)
    for s in data:
        print(s, "->", encode(s, m))
