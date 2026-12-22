"""Iterative adjacent-pair merging (BPE-style) codec for integer sequences.

Intended for compressing discrete sensor telemetry streams whose symbols are
non-negative integers.

Algorithm (``train_merges``):
    1. Let ``max_id`` be the largest symbol across all training sequences.
    2. Repeat ``num_merges`` times:
       a. Count every adjacent pair ``(a, b)`` across all sequences
          (each position counts once, so ``[7, 7, 7]`` contributes 2 to (7, 7)).
       b. Pick the most frequent pair; ties go to the lexicographically
          smallest pair.
       c. Assign it the next ID (``max_id + 1``, ``max_id + 2``, ...).
       d. Replace occurrences scanning left to right, non-overlapping
          (``[7, 7, 7]`` -> ``[N, 7]``).
    Training stops early if no adjacent pairs remain.

``encode`` replays the learned merges in order on a new sequence, which
reproduces exactly what training did to the training data. ``decode``
inverts it.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]  # ((left, right), new_id)

__all__ = ["train_merges", "encode", "decode"]


def _merge_pair(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair`` left to right."""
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


def train_merges(seqs: Sequence[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Returns an ordered list of ``((left, right), new_id)``. New IDs start at
    ``max_id + 1`` where ``max_id`` is the largest symbol in ``seqs``
    (``-1`` if every sequence is empty, so IDs start at 0).
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    work = [list(s) for s in seqs]
    for s in work:
        for x in s:
            if not isinstance(x, int) or isinstance(x, bool):
                raise TypeError(f"symbols must be int, got {type(x).__name__}")

    max_id = max((x for s in work for x in s), default=-1)
    next_id = max_id + 1
    merges: List[Merge] = []

    for _ in range(num_merges):
        counts = _count_pairs(work)
        if not counts:
            break
        # Highest count first, then lexicographically smallest pair.
        pair = min(counts, key=lambda p: (-counts[p], p))
        new_id = next_id
        next_id += 1
        merges.append((pair, new_id))
        work = [_merge_pair(s, pair, new_id) for s in work]

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply ``merges`` (in training order) to ``seq``.

    Raises ``ValueError`` if ``seq`` already contains a symbol in the merge-ID
    range, since that would make the encoding ambiguous and undecodable.
    """
    out = list(seq)
    if not merges:
        return out
    first_new = min(new_id for _, new_id in merges)
    for x in out:
        if x >= first_new:
            raise ValueError(
                f"symbol {x} collides with merge IDs (>= {first_new}); "
                "retrain with this symbol present in the training data"
            )
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge_pair(out, pair, new_id)
    return out


def decode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Invert ``encode`` by recursively expanding merged IDs."""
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
    data = [[1, 2, 3, 1, 2, 3, 1, 2], [3, 1, 2, 2, 2, 2], [5, 5, 5]]
    m = train_merges(data, 4)
    print("merges:", m)
    for s in data:
        e = encode(s, m)
        assert decode(e, m) == s
        print(s, "->", e)
