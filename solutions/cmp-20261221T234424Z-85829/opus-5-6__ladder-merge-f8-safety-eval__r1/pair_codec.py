"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

Public API:
    train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    encode(seq, merges) -> list[int]

A merge is ((a, b), new_id): every non-overlapping occurrence of the adjacent
pair (a, b), scanned left to right, is replaced by new_id.
"""

from collections import Counter
from typing import Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]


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
    """Learn up to `num_merges` merges from `seqs`.

    Each step picks the most frequent adjacent pair (ties broken by the
    lexicographically smallest pair), assigns it the next unused ID (starting
    at max_id + 1, where max_id is the largest integer in the input), and
    merges it in every sequence. Stops early if no adjacent pairs remain.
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
        merges.append((pair, next_id))
        work = [_apply_merge(s, pair, next_id) for s in work]
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Iterable[Merge]) -> List[int]:
    """Apply learned merges to `seq` in the order they were learned."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _apply_merge(out, tuple(pair), new_id)
    return out


__all__ = ["train_merges", "encode"]
