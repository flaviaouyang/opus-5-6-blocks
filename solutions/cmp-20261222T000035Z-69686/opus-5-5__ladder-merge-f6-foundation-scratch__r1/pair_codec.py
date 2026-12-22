"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> dict[(int, int), int]
    Learn up to ``num_merges`` merges. The result is an insertion-ordered dict
    mapping each merged pair to its new ID; IDs are assigned consecutively
    starting at ``max_id + 1`` where ``max_id`` is the largest ID in ``seqs``.

encode(seq, merges) -> list[int]
    Apply learned merges to a new sequence, producing exactly the result that
    replaying the merges in training order would give.

Semantics
---------
* Pair frequency is the number of adjacent positions holding that pair,
  summed over all sequences (standard BPE counting; for runs like
  ``a a a`` the pair ``(a, a)`` counts 2).
* Ties in frequency are broken by the lexicographically smallest pair.
* Merges are applied non-overlapping, left to right (``a a a`` -> ``X a``).
* Merges never cross sequence boundaries.
* Training stops early if no adjacent pairs remain.

Training is incremental: identical sequences are deduplicated, pair counts
and a pair -> sequence index are updated only for sequences touched by each
merge, and the best pair is selected with a lazily-invalidated heap.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple, Union

Pair = Tuple[int, int]
Merges = Dict[Pair, int]

__all__ = ["train_merges", "encode"]


def _merge_seq(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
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


def _pair_counts(seq: Sequence[int]) -> Counter:
    return Counter(zip(seq, seq[1:]))


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> Merges:
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Returns an ordered dict ``{(left, right): new_id}``; iteration order is
    merge order, and new IDs are consecutive from ``max_id + 1``.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate sequences: words[k] is a unique sequence, freqs[k] its count.
    seq_counter: Counter = Counter(tuple(s) for s in seqs)
    words: List[List[int]] = [list(w) for w in seq_counter]
    freqs: List[int] = list(seq_counter.values())

    max_id = max((max(w) for w in words if w), default=-1)
    next_id = max_id + 1

    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, set] = defaultdict(set)  # pair -> indices of words containing it
    for k, w in enumerate(words):
        f = freqs[k]
        for p, c in _pair_counts(w).items():
            counts[p] += c * f
            where[p].add(k)

    # Max-heap keyed by (-count, pair): smallest tuple = highest count, then
    # lexicographically smallest pair. Stale entries are skipped on pop.
    heap = [(-c, p) for p, c in counts.items() if c > 0]
    heapq.heapify(heap)

    merges: Merges = {}
    while len(merges) < num_merges and heap:
        neg_c, pair = heapq.heappop(heap)
        if counts.get(pair, 0) != -neg_c or -neg_c <= 0:
            continue  # stale entry

        new_id = next_id
        next_id += 1
        merges[pair] = new_id

        changed: set = set()
        for k in list(where[pair]):
            old = words[k]
            new = _merge_seq(old, pair, new_id)
            f = freqs[k]
            delta = _pair_counts(new)
            delta.subtract(_pair_counts(old))
            for p, d in delta.items():
                if d == 0:
                    continue
                counts[p] += d * f
                changed.add(p)
            for p in set(zip(old, old[1:])) - set(zip(new, new[1:])):
                where[p].discard(k)
            for p in zip(new, new[1:]):
                where[p].add(k)
            words[k] = new

        for p in changed:
            c = counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                counts.pop(p, None)
                where.pop(p, None)

    return merges


def encode(
    seq: Sequence[int],
    merges: Union[Mapping[Pair, int], Iterable[Tuple[Pair, int]]],
) -> List[int]:
    """Encode ``seq`` using ``merges`` (as returned by :func:`train_merges`).

    Repeatedly merges the present pair with the earliest-learned rank. This is
    equivalent to replaying every merge in training order, because a merge can
    only introduce pairs involving its new (later-ranked) ID.
    """
    if not isinstance(merges, Mapping):
        merges = dict(merges)
    rank = {p: r for r, p in enumerate(merges)}
    ids = list(seq)
    while len(ids) >= 2:
        best = min(set(zip(ids, ids[1:])), key=lambda p: rank.get(p, float("inf")))
        if best not in rank:
            break
        ids = _merge_seq(ids, best, merges[best])
    return ids


if __name__ == "__main__":
    data = [[1, 2, 3, 1, 2, 3, 1, 2], [2, 3, 2, 3], [0, 0, 0, 0, 0]]
    m = train_merges(data, 5)
    print("merges:", m)
    for s in data:
        print(s, "->", encode(s, m))
