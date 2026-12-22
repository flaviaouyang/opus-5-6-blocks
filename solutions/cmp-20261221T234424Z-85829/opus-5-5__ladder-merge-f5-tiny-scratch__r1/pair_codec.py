"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merge rules from a corpus of integer sequences.
encode(seq, merges) -> list[int]
    Apply learned merge rules, in training order, to a new sequence.

Conventions
-----------
* Pair frequency counts every adjacent position across all sequences (so the
  sequence ``[7, 7, 7]`` contributes 2 to the count of ``(7, 7)``), as in
  standard BPE. Pairs never span sequence boundaries.
* Ties in frequency are broken by choosing the lexicographically smallest pair,
  i.e. smallest first element, then smallest second element.
* New IDs start at ``max_id + 1`` where ``max_id`` is the largest ID in the
  training corpus (or ``-1`` if the corpus is empty), and increase by one per merge.
* Applying a merge scans left to right and replaces non-overlapping
  occurrences: ``[7, 7, 7]`` with rule ``(7, 7) -> 9`` becomes ``[9, 7]``.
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


def _apply_merge(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair`` scanning left to right."""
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
    """Learn up to ``num_merges`` merge rules from ``seqs``.

    Returns a list of ``((a, b), new_id)`` in the order they were learned.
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
        # Highest count first; among ties, lexicographically smallest pair.
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append((best, next_id))
        work = [_apply_merge(s, best, next_id) for s in work]
        next_id += 1

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Encode ``seq`` by applying ``merges`` in the order they were learned."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _apply_merge(out, pair, new_id)
    return out


if __name__ == "__main__":
    # Small self-check.
    corpus = [[1, 2, 1, 2, 3], [1, 2, 3], [3, 3, 3]]
    m = train_merges(corpus, 3)
    print("merges:", m)
    for s in corpus:
        print(s, "->", encode(s, m))
