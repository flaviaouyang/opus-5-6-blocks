"""Iterative adjacent-pair merging codec for discrete integer telemetry streams.

Training repeatedly:
  1. counts every adjacent pair (a, b) across all sequences,
  2. picks the most frequent pair, breaking ties by the lexicographically
     smallest (a, b) tuple,
  3. assigns it the next integer ID (starting at max_id + 1, where max_id is
     the largest symbol seen in the training data),
  4. replaces non-overlapping occurrences of the pair, scanning left to right.

Notes on semantics:
  * Pair frequency is the raw count of adjacent positions, so a run like
    [7, 7, 7] contributes 2 to (7, 7) even though only one merge can be
    applied to it (the left-most one, giving [new, 7]).
  * Training stops early if no pair occurs at least once, so the returned
    merge list may be shorter than ``num_merges``.
  * Pairs are counted only within a sequence, never across sequence boundaries.

Merges are returned as an ordered list of ((a, b), new_id) tuples. ``encode``
applies them in that order, reproducing exactly what training did to its
own sequences.
"""

from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode", "decode"]


def _count_pairs(seqs: Iterable[Sequence[int]]) -> Counter:
    counts: Counter = Counter()
    for s in seqs:
        counts.update(zip(s, s[1:]))
    return counts


def _merge_pair(seq: List[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair`` left to right."""
    a, b = pair
    n = len(seq)
    out: List[int] = []
    i = 0
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def train_merges(seqs: Sequence[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Returns an ordered list of ((a, b), new_id). Input sequences are not
    modified.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    work = [list(s) for s in seqs]
    for s in work:
        for x in s:
            if not isinstance(x, int) or isinstance(x, bool):
                raise TypeError(f"sequence elements must be int, got {type(x).__name__}")

    max_id = max((x for s in work for x in s), default=-1)
    next_id = max_id + 1
    merges: List[Merge] = []

    for _ in range(num_merges):
        counts = _count_pairs(work)
        if not counts:
            break
        # Highest count first; among equal counts, smallest (a, b).
        best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        work = [_merge_pair(s, best, next_id) if len(s) > 1 else s for s in work]
        merges.append((best, next_id))
        next_id += 1

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Encode ``seq`` by applying ``merges`` in training order."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge_pair(out, pair, new_id)
    return out


def decode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Invert ``encode``: expand merged IDs back to original symbols."""
    table: Dict[int, Pair] = {new_id: pair for pair, new_id in merges}
    out: List[int] = []
    stack = list(reversed(seq))
    while stack:
        x = stack.pop()
        pair = table.get(x)
        if pair is None:
            out.append(x)
        else:
            stack.append(pair[1])
            stack.append(pair[0])
    return out


if __name__ == "__main__":
    data = [[1, 2, 3, 1, 2, 3, 1, 2], [3, 1, 2, 2, 2, 2]]
    m = train_merges(data, 4)
    print("merges:", m)
    for s in data:
        e = encode(s, m)
        assert decode(e, m) == s
        print(s, "->", e)
