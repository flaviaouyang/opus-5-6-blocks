"""Iterative adjacent-pair merging (byte-pair-encoding style) for integer sequences.

    merges = train_merges([[1, 2, 1, 2, 3], [1, 2, 3]], num_merges=2)
    # {(1, 2): 4, (4, 3): 5}
    encode([1, 2, 3, 1, 2], merges)
    # [5, 4]
"""

from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merges = Dict[Pair, int]

__all__ = ["train_merges", "encode"]


def _merge_pair(seq: List[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of `pair`, scanning left to right."""
    first, second = pair
    out = []
    i, last = 0, len(seq) - 1
    while i <= last:
        if i < last and seq[i] == first and seq[i + 1] == second:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> Merges:
    """Learn up to `num_merges` pair merges from `seqs`.

    Returns a dict mapping each merged pair to its new ID, in the order learned.
    IDs are consecutive from `max_id + 1`, where `max_id` is the largest value
    in `seqs`. Fewer merges are returned if no adjacent pairs remain.

    Frequency is the number of adjacent positions holding the pair, so
    `[7, 7, 7]` counts `(7, 7)` twice even though only one merge can apply.
    Pairs never span two sequences. The input is not modified.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    work = [list(seq) for seq in seqs]
    next_id = max((max(seq) for seq in work if seq), default=-1) + 1

    merges: Merges = {}
    for _ in range(num_merges):
        counts: Counter = Counter()
        for seq in work:
            counts.update(zip(seq, seq[1:]))
        if not counts:
            break
        # Highest count first, then lexicographically smallest pair.
        best = min(counts, key=lambda pair: (-counts[pair], pair))
        merges[best] = next_id
        work = [_merge_pair(seq, best, next_id) for seq in work]
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Merges) -> List[int]:
    """Apply `merges` to `seq` in the order they were learned.

    Values not seen in training pass through unchanged, except that a raw value
    equal to a merged ID raises ValueError: the output would be ambiguous.
    """
    out = list(seq)
    clashes = set(out).intersection(merges.values())
    if clashes:
        raise ValueError(f"input values collide with merged IDs: {sorted(clashes)}")

    # Always taking the lowest-ID pair present is equivalent to replaying every
    # merge in order (a merge only creates pairs with higher IDs), but skips
    # merges that do not occur in this sequence.
    while True:
        present = merges.keys() & set(zip(out, out[1:]))
        if not present:
            return out
        pair = min(present, key=merges.__getitem__)
        out = _merge_pair(out, pair, merges[pair])
