"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

Public API:
    train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    encode(seq, merges) -> list[int]

Each merge is ``((a, b), new_id)``. New IDs start at ``max_id + 1`` where
``max_id`` is the largest ID in the training data (or -1 if the data is empty),
and increase by one per merge.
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
    """Replace non-overlapping occurrences of ``pair``, scanning left to right."""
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
    """Learn up to ``num_merges`` merges from ``seqs``.

    At each step the most frequent adjacent pair is chosen (frequency counts
    every adjacent position); ties go to the lexicographically smallest pair.
    Training stops early if no adjacent pairs remain.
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
        # Highest count first; among equal counts, smallest pair.
        pair = min(counts, key=lambda p: (-counts[p], p))
        work = [_apply_merge(s, pair, next_id) for s in work]
        merges.append((pair, next_id))
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Encode ``seq`` by applying ``merges`` in the order they were learned."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _apply_merge(out, tuple(pair), new_id)
    return out
