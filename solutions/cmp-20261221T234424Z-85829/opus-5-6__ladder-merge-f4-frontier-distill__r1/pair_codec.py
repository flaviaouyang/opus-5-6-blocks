"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

Training
--------
``train_merges(seqs, num_merges)`` repeatedly:

1. Counts every adjacent pair ``(a, b)`` across all sequences. Counting is
   over *all* adjacent positions, so a run like ``[7, 7, 7]`` contributes 2 to
   the count of ``(7, 7)`` (the standard BPE convention).
2. Picks the pair with the highest count; ties are broken by choosing the
   lexicographically smallest pair.
3. Assigns it the next integer ID. The first new ID is ``max_id + 1`` where
   ``max_id`` is the largest ID appearing in the input (``-1`` if the input
   contains no IDs), and each subsequent merge gets the following integer.
4. Replaces occurrences of the pair in every sequence, scanning left to right
   and never merging overlapping occurrences (``[7, 7, 7]`` -> ``[N, 7]``).

Training stops early if no adjacent pairs remain.

Encoding
--------
``encode(seq, merges)`` applies the learned merges to a new sequence, producing
exactly the result of applying each merge in training order.

``merges`` is a list of ``((a, b), new_id)`` tuples in the order learned.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode", "decode", "merge_pair"]


def _pair_counts(seq: Sequence[int]) -> Counter:
    return Counter(zip(seq, seq[1:]))


def merge_pair(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair`` in ``seq``, left to right."""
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


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` merges from ``seqs``.

    Returns a list of ``((a, b), new_id)`` in the order they were learned.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate identical sequences and track multiplicity; results are
    # identical to processing every copy, but much cheaper on real corpora.
    weights: Dict[Tuple[int, ...], int] = Counter(tuple(s) for s in seqs)
    work: List[List[int]] = [list(s) for s in weights]
    mult: List[int] = list(weights.values())

    max_id = max((x for s in work for x in s), default=-1)
    next_id = max_id + 1

    # Global pair counts, plus an index of which sequences contain each pair,
    # so each merge only touches the sequences it actually affects.
    counts: Counter = Counter()
    where: Dict[Pair, set] = {}
    for idx, s in enumerate(work):
        for p, c in _pair_counts(s).items():
            counts[p] += c * mult[idx]
            where.setdefault(p, set()).add(idx)

    merges: List[Merge] = []
    for _ in range(num_merges):
        if not counts:
            break
        # Highest count, then lexicographically smallest pair.
        best = min(counts, key=lambda p: (-counts[p], p))
        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        for idx in list(where.get(best, ())):
            old = work[idx]
            new = merge_pair(old, best, new_id)
            m = mult[idx]
            old_pc = _pair_counts(old)
            new_pc = _pair_counts(new)
            for p, c in old_pc.items():
                counts[p] -= c * m
                if counts[p] <= 0:
                    del counts[p]
                if p not in new_pc:
                    s = where.get(p)
                    if s is not None:
                        s.discard(idx)
                        if not s:
                            del where[p]
            for p, c in new_pc.items():
                counts[p] += c * m
                where.setdefault(p, set()).add(idx)
            work[idx] = new

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply ``merges`` (in training order) to ``seq``.

    Uses the rank-based formulation: repeatedly merge the present pair with the
    lowest merge rank. This is equivalent to applying each merge in order,
    because a pair can only appear after all lower-ranked merges that create
    its constituents, and merging rank ``r`` only creates pairs of rank > ``r``.
    """
    ranks: Dict[Pair, Tuple[int, int]] = {}
    for rank, (pair, new_id) in enumerate(merges):
        pair = (pair[0], pair[1])
        if pair not in ranks:  # first occurrence wins, as in sequential application
            ranks[pair] = (rank, new_id)

    out = list(seq)
    inf = (len(merges), 0)
    while len(out) >= 2:
        best = min(zip(out, out[1:]), key=lambda p: ranks.get(p, inf))
        if best not in ranks:
            break
        out = merge_pair(out, best, ranks[best][1])
    return out


def decode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Invert ``encode``: expand merged IDs back to base IDs."""
    table: Dict[int, Pair] = {new_id: (pair[0], pair[1]) for pair, new_id in merges}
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
