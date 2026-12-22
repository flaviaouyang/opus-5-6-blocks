"""Iterative adjacent-pair merging (BPE-style) for integer telemetry sequences.

Training repeatedly finds the most frequent adjacent pair across all
sequences, assigns it a fresh integer ID, and replaces every
non-overlapping occurrence (scanning left to right) with that ID.

Conventions
-----------
* Pair frequency counts *every* adjacent position, including overlapping
  ones (so ``[7, 7, 7]`` counts ``(7, 7)`` twice). Replacement, however, is
  non-overlapping and greedy left-to-right (``[7, 7, 7]`` -> ``[N, 7]``).
* Ties on frequency are broken by the lexicographically smallest pair,
  i.e. smallest first element, then smallest second element.
* New IDs start at ``max_id + 1`` where ``max_id`` is the largest symbol
  seen in the training data (``-1`` if the data is empty), and increase by
  one per merge.
* Training stops early if no adjacent pairs remain.

Merges are returned as an ordered list of ``((a, b), new_id)`` tuples;
``encode`` applies them in that same order.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode", "decode"]


def _count_pairs(seqs: Iterable[Sequence[int]]) -> Counter:
    counts: Counter = Counter()
    for s in seqs:
        counts.update(zip(s, s[1:]))
    return counts


def _merge_pair(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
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
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Returns an ordered list of ``((a, b), new_id)``.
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
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append((best, next_id))
        work = [_merge_pair(s, best, next_id) for s in work]
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Compress ``seq`` by applying ``merges`` in training order."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge_pair(out, pair, new_id)
    return out


def decode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Invert ``encode``: expand merged IDs back to original symbols."""
    expand = {new_id: pair for pair, new_id in merges}
    out: List[int] = []
    stack = list(reversed(seq))
    while stack:
        x = stack.pop()
        if x in expand:
            a, b = expand[x]
            stack.append(b)
            stack.append(a)
        else:
            out.append(x)
    return out
