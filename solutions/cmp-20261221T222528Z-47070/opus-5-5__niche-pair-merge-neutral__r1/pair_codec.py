"""Iterative adjacent-pair merging (byte-pair-encoding style) for integer streams.

Intended for compressing discrete sensor telemetry: frequently co-occurring
adjacent symbols are repeatedly replaced by fresh integer IDs.

Conventions
-----------
* New IDs start at ``max_id + 1`` where ``max_id`` is the largest symbol in the
  training data (``-1`` if the data is empty), and increase by one per merge.
* Pair frequency is the plain count of adjacent positions (overlapping
  occurrences such as ``x x x`` count ``(x, x)`` twice), as in standard BPE.
* Ties on frequency go to the lexicographically smallest pair ``(a, b)``.
* Merges are applied left-to-right, non-overlapping: ``x x x -> N x``.
* Training stops early if no adjacent pairs remain.

A learned merge table is a list of ``((a, b), new_id)`` tuples in the order
they were learned; ``encode`` replays them in that order.
"""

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


def _merge(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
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

    Returns a list of ``((a, b), new_id)`` in learning order.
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
        # Highest count wins; among equal counts, smallest pair wins.
        best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        merges.append((best, next_id))
        work = [_merge(s, best, next_id) for s in work]
        next_id += 1
    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply learned ``merges`` to ``seq`` in learning order."""
    out = list(seq)
    for pair, new_id in merges:
        if len(out) < 2:
            break
        out = _merge(out, tuple(pair), new_id)
    return out


def decode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Invert ``encode``: expand merged IDs back to original symbols."""
    table = {new_id: tuple(pair) for pair, new_id in merges}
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


if __name__ == "__main__":
    data = [[1, 2, 3, 1, 2, 3, 1, 2], [3, 1, 2, 2, 2]]
    m = train_merges(data, 3)
    print("merges:", m)
    for s in data:
        e = encode(s, m)
        assert decode(e, m) == s
        print(s, "->", e)
