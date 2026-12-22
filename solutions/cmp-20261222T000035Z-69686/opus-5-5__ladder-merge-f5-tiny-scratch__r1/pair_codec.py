"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

API
---
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to `num_merges` merge rules. Each rule is ((a, b), new_id), in the
    order they were learned. New IDs start at max(all ids in seqs) + 1.

encode(seq, merges) -> list[int]
    Apply learned merge rules, in learned order, to a single sequence.

Conventions
-----------
* Pair frequency is the plain count of adjacent positions (i, i+1) across all
  sequences. Pairs never span sequence boundaries.
* Ties on frequency are broken by the lexicographically smallest pair, i.e.
  smallest `a`, then smallest `b`.
* Applying a merge replaces occurrences scanning left to right without
  overlap: [x, x, x] with rule (x, x) -> z becomes [z, x].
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


def _merge_seq(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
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


def train_merges(seqs: Sequence[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to `num_merges` merge rules from `seqs`.

    Input sequences are not modified.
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
        # Highest count first; among equal counts, smallest pair wins.
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append((best, next_id))
        work = [_merge_seq(s, best, next_id) for s in work]
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Encode `seq` by applying `merges` in the order they were learned."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge_seq(out, pair, new_id)
    return out


if __name__ == "__main__":
    # Small self-check.
    data = [[1, 2, 1, 2, 3], [1, 2, 3, 3, 3]]
    m = train_merges(data, 3)
    # (1,2) x3 -> 4. Then (3,3) and (4,3) both occur twice; the tie goes to
    # the lexicographically smaller (3,3) -> 5. Then (4,3) -> 6.
    assert m == [((1, 2), 4), ((3, 3), 5), ((4, 3), 6)], m
    assert encode([1, 2, 1, 2, 3], m) == [4, 6]
    assert encode([3, 3, 3], [((3, 3), 9)]) == [9, 3]  # non-overlapping, L->R
    assert train_merges([], 5) == []
    assert train_merges([[7]], 5) == []
    # Encoding the training data reproduces the training-time result.
    print("merges:", m)
    print("encoded:", [encode(s, m) for s in data])
    print("ok")
