"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Training repeatedly finds the most frequent adjacent pair across all
sequences (ties broken by the lexicographically smallest pair), assigns it
the next unused integer ID (starting at ``max_id + 1``), and replaces every
non-overlapping occurrence, scanning left to right.

Pair counting counts every adjacent position, so a run like ``[a, a, a]``
contributes 2 to the count of ``(a, a)`` even though only one merge applies.
"""

from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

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


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` merges from ``seqs``.

    Returns an ordered list of ``((left, right), new_id)``. Stops early if no
    adjacent pairs remain. Input sequences are not modified.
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
        # Highest count first; ties -> lexicographically smallest pair.
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append((best, next_id))
        work = [_merge_pair(s, best, next_id) for s in work]
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Iterable[Merge]) -> List[int]:
    """Apply learned merges to ``seq`` in training order."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge_pair(out, tuple(pair), new_id)
    return out


def decode(seq: Sequence[int], merges: Iterable[Merge]) -> List[int]:
    """Invert ``encode``: expand merged IDs back to base IDs."""
    table: Dict[int, Pair] = {new_id: tuple(pair) for pair, new_id in merges}
    out: List[int] = []
    stack = list(reversed(seq))
    while stack:
        x = stack.pop()
        if x in table:
            a, b = table[x]
            stack.append(b)
            stack.append(a)
        else:
            out.append(x)
    return out
