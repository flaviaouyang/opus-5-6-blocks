"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

train_merges(seqs, num_merges) -> list of ((a, b), new_id)
encode(seq, merges)            -> list[int]

Each merge step:
  * counts every adjacent pair across all sequences,
  * picks the most frequent pair, breaking ties by the lexicographically
    smallest (a, b),
  * assigns it the next ID (first merge gets max_id + 1, where max_id is the
    largest ID in the training data),
  * replaces non-overlapping occurrences scanning left to right
    (so [x, x, x] with pair (x, x) becomes [new, x]).

Training stops early if no adjacent pairs remain.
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

    Returns an ordered list of ((a, b), new_id). The input is not modified.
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
        # Highest count first; among equal counts, smallest pair.
        best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        merges.append((best, next_id))
        work = [_apply_merge(s, best, next_id) for s in work]
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Encode `seq` by applying `merges` in the order they were learned."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _apply_merge(out, pair, new_id)
    return out


if __name__ == "__main__":
    data = [[1, 2, 3, 1, 2], [1, 2, 1, 2, 3], [3, 3, 3]]
    m = train_merges(data, 4)
    print("merges:", m)
    for s in data:
        print(s, "->", encode(s, m))
