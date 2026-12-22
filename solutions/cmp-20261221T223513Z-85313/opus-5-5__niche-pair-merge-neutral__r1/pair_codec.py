"""Iterative adjacent-pair merging codec for discrete integer telemetry streams.

Training repeatedly finds the most frequent adjacent pair across all sequences
(ties broken by the lexicographically smallest pair), assigns it a fresh
integer ID (starting at ``max_id + 1``), and replaces every non-overlapping
occurrence, scanning left to right.

Notes on semantics:
  * Pair frequency counts every adjacent position, so ``[7, 7, 7]`` contributes
    a count of 2 for ``(7, 7)``, even though only one merge can be applied.
  * ``max_id`` is the largest token in the training data (or -1 if the data is
    empty, so the first new ID is 0).
  * Training stops early if no adjacent pairs remain.
  * Pairs never span sequence boundaries.
"""

from collections import Counter
from typing import Dict, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode", "decode"]


def _count_pairs(seqs: Sequence[Sequence[int]]) -> Counter:
    counts: Counter = Counter()
    for s in seqs:
        counts.update(zip(s, s[1:]))
    return counts


def _apply_merge(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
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


def train_merges(seqs: Sequence[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` merges from ``seqs``.

    Returns a list of ``((a, b), new_id)`` in the order they were learned.
    The input is not modified.
    """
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
        best_count = max(counts.values())
        pair = min(p for p, c in counts.items() if c == best_count)
        merges.append((pair, next_id))
        work = [_apply_merge(s, pair, next_id) for s in work]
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


def decode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Invert ``encode`` by recursively expanding merged IDs."""
    table: Dict[int, Pair] = {new_id: tuple(pair) for pair, new_id in merges}
    out: List[int] = []
    stack = list(reversed(seq))
    while stack:
        t = stack.pop()
        if t in table:
            a, b = table[t]
            stack.append(b)
            stack.append(a)
        else:
            out.append(t)
    return out
