"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

Usage:
    merges = train_merges(seqs, num_merges)
    ids = encode(seq, merges)

`merges` is an ordered list of ((left, right), new_id) tuples. New IDs are
assigned consecutively starting at max_id + 1, where max_id is the largest ID
present in the training sequences (or -1 if there are none, so IDs start at 0).
"""

from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]


def _count_pairs(seqs: Iterable[Sequence[int]]) -> Counter:
    """Count all adjacent pairs (overlapping occurrences included)."""
    counts: Counter = Counter()
    for seq in seqs:
        counts.update(zip(seq, seq[1:]))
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
    """Learn up to `num_merges` merges from `seqs`.

    At each step the most frequent adjacent pair is chosen; ties are broken by
    picking the lexicographically smallest pair. Training stops early if no
    adjacent pairs remain. The input sequences are not modified.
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
        best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        work = [_merge_seq(s, best, next_id) for s in work]
        merges.append((best, next_id))
        next_id += 1

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply learned merges to `seq` in the order they were learned."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge_seq(out, pair, new_id)
    return out


def decode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Invert `encode`: expand merged IDs back to the original base IDs."""
    table: Dict[int, Pair] = {new_id: pair for pair, new_id in merges}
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


__all__ = ["train_merges", "encode", "decode"]
