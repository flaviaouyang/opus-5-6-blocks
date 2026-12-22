"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to `num_merges` merge rules from a corpus of integer sequences.

encode(seq, merges) -> list[int]
    Apply learned merge rules, in training order, to a single sequence.

Conventions
-----------
* Pair frequency counts every adjacent position, so ``[7, 7, 7]`` contributes
  2 occurrences of ``(7, 7)``.
* Ties on frequency are broken by choosing the lexicographically smallest pair.
* New IDs start at ``max_id + 1``, where ``max_id`` is the largest ID in the
  training corpus, and increase by 1 per merge.
* Merges are applied left to right without overlap: ``[7, 7, 7]`` with the
  rule ``(7, 7) -> 9`` becomes ``[9, 7]``.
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


def _merge_pair(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of `pair`, scanning left to right."""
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
    """Learn up to `num_merges` merge rules from `seqs`.

    Returns a list of ``((left_id, right_id), new_id)`` in the order learned.
    The input sequences are not modified.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    work = [list(s) for s in seqs]
    all_ids = [x for s in work for x in s]
    if not all_ids:
        return []
    next_id = max(all_ids) + 1

    merges: List[Merge] = []
    for _ in range(num_merges):
        counts = _count_pairs(work)
        if not counts:
            break
        # Highest count first; ties -> lexicographically smallest pair.
        best = min(counts, key=lambda p: (-counts[p], p))
        work = [_merge_pair(s, best, next_id) for s in work]
        merges.append((best, next_id))
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Encode `seq` by applying `merges` in the order they were learned."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge_pair(out, pair, new_id)
    return out


if __name__ == "__main__":
    corpus = [[1, 2, 3, 1, 2, 3], [1, 2, 4], [3, 3, 3]]
    m = train_merges(corpus, 4)
    print("merges:", m)
    for s in corpus:
        print(s, "->", encode(s, m))
