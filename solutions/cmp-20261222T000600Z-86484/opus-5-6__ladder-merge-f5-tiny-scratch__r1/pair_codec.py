"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

API
---
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to `num_merges` merge rules. Each rule is ((left, right), new_id).
    New IDs start at max_id + 1, where max_id is the largest ID in `seqs`
    (or -1 if `seqs` contains no IDs, so new IDs start at 0).

encode(seq, merges) -> list[int]
    Apply the learned merge rules, in training order, to a single sequence.

Rules
-----
* At each step the most frequent adjacent pair is chosen. Counts are of raw
  adjacent positions (so ``[1, 1, 1]`` counts ``(1, 1)`` twice).
* Ties are broken by choosing the lexicographically smallest pair.
* Merges are applied left to right without overlap: ``[1, 1, 1]`` merging
  ``(1, 1) -> 9`` gives ``[9, 1]``.
* Training stops early if no adjacent pairs remain.
"""

from collections import Counter
from typing import Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode"]


def _count_pairs(seqs: Iterable[Sequence[int]]) -> Counter:
    counts: Counter = Counter()
    for seq in seqs:
        counts.update(zip(seq, seq[1:]))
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
        # Highest count first; among equal counts, the smallest pair wins.
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append((best, next_id))
        work = [_merge_pair(s, best, next_id) for s in work]
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Iterable[Merge]) -> List[int]:
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge_pair(out, pair, new_id)
    return out


if __name__ == "__main__":
    data = [[1, 2, 3, 1, 2], [1, 2, 1, 1, 1]]
    m = train_merges(data, 3)
    print("merges:", m)
    for s in data:
        print(s, "->", encode(s, m))
