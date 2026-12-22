"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

train_merges(seqs, num_merges) -> list of ((a, b), new_id)
encode(seq, merges)            -> list[int]

Conventions:
  * Pair frequency counts every adjacent occurrence (so (5,5,5) contributes 2
    to the pair (5,5)), as in standard BPE.
  * Ties on frequency are broken by the lexicographically smallest pair.
  * New IDs start at max_id + 1, where max_id is the largest ID seen in the
    training data (or -1 if the data is empty, so the first new ID is 0).
  * Merges are applied left-to-right without overlap: (5,5,5) -> (X,5).
  * Training stops early if no adjacent pairs remain.
"""

from collections import Counter
from typing import Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode"]


def _merge_seq(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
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
        # Highest count first, then lexicographically smallest pair.
        best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        merges.append((best, next_id))
        work = [_merge_seq(s, best, next_id) if len(s) > 1 else s for s in work]
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge_seq(out, pair, new_id)
    return out


if __name__ == "__main__":
    data = [[1, 2, 3, 1, 2], [1, 2, 1, 2, 3], [5, 5, 5]]
    m = train_merges(data, 3)
    print("merges:", m)
    for s in data:
        print(s, "->", encode(s, m))
    assert train_merges([[5, 5, 5]], 1) == [((5, 5), 6)]
    assert encode([5, 5, 5], [((5, 5), 6)]) == [6, 5]
    assert train_merges([[2, 1, 1, 2]], 1) == [((1, 1), 3)]  # tie -> smallest
    assert train_merges([], 5) == [] and train_merges([[7]], 5) == []
    print("ok")
