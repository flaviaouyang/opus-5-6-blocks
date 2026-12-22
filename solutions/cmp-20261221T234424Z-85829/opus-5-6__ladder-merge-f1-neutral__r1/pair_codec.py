"""Iterative adjacent-pair merging for sequences of integer symbols.

``train_merges`` repeatedly replaces the most frequent adjacent pair with a new
integer ID and returns the learned merges. ``encode`` applies those merges to a
sequence.

    >>> merges = train_merges([[1, 2, 1, 2, 3], [1, 2, 3]], num_merges=2)
    >>> merges
    {(1, 2): 4, (4, 3): 5}
    >>> encode([1, 2, 3, 1, 2], merges)
    [5, 4]

Conventions:

* A pair's frequency is the number of adjacent positions where it occurs, so
  overlapping occurrences all count: ``[7, 7, 7]`` contains ``(7, 7)`` twice,
  although only one non-overlapping merge is possible there.
* Pairs never span two sequences.
* Training stops early once no adjacent pairs are left, so fewer than
  ``num_merges`` merges may be returned.
"""

import heapq
from collections import defaultdict
from operator import index
from typing import Dict, Iterable, List, Tuple

__all__ = ["train_merges", "encode"]

Pair = Tuple[int, int]
Merges = Dict[Pair, int]


def train_merges(seqs: Iterable[Iterable[int]], num_merges: int) -> Merges:
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Each step merges the most frequent adjacent pair, taking the
    lexicographically smallest on ties. New IDs count up from ``max_id + 1``,
    where ``max_id`` is the largest symbol in ``seqs``.

    Returns a dict mapping ``(left, right)`` to its new ID, in merge order.
    The input is not modified.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # All sequences share flat arrays, linked by position. A link of -1 marks a
    # sequence boundary; a symbol of None marks a position absorbed by a merge.
    syms: list = []
    prev: List[int] = []
    nxt: List[int] = []
    for seq in seqs:
        start = len(syms)
        syms.extend(index(s) for s in seq)  # index() also unwraps NumPy ints
        end = len(syms)
        if end > start:
            prev.append(-1)
            prev.extend(range(start, end - 1))
            nxt.extend(range(start + 1, end))
            nxt.append(-1)

    merges: Merges = {}
    if not syms:
        return merges
    next_id = max(syms) + 1

    # pair -> positions of its left element; the set's size is the frequency.
    where = defaultdict(set)
    for i, j in enumerate(nxt):
        if j != -1:
            where[syms[i], syms[j]].add(i)

    # Max-heap by frequency, then smallest pair. Entries are never updated in
    # place: a fresh one is pushed on every change and stale ones are skipped.
    heap = [(-len(positions), pair) for pair, positions in where.items()]
    heapq.heapify(heap)

    while heap and len(merges) < num_merges:
        neg_count, pair = heapq.heappop(heap)
        if len(where.get(pair, ())) != -neg_count:
            continue

        left, right = pair
        new_id = next_id
        next_id += 1
        merges[pair] = new_id
        changed = set()

        for i in sorted(where.pop(pair)):
            j = nxt[i]
            # An overlapping merge just to the left may have consumed this one.
            if syms[i] != left or j == -1 or syms[j] != right:
                continue
            before, after = prev[i], nxt[j]

            if before != -1:
                old = (syms[before], left)
                if old != pair:
                    where[old].discard(before)
                    changed.add(old)
                new = (syms[before], new_id)
                where[new].add(before)
                changed.add(new)
            if after != -1:
                old = (right, syms[after])
                if old != pair:
                    where[old].discard(j)
                    changed.add(old)
                new = (new_id, syms[after])
                where[new].add(i)
                changed.add(new)
                prev[after] = i

            syms[i] = new_id
            syms[j] = None
            nxt[i] = after

        for p in changed:
            count = len(where[p])
            if count:
                heapq.heappush(heap, (-count, p))
            else:
                del where[p]

    return merges


def encode(seq: Iterable[int], merges: Merges) -> List[int]:
    """Apply ``merges`` (from :func:`train_merges`) to ``seq`` in learned order.

    Symbols not seen in training pass through unchanged, except that a symbol
    equal to a merge ID raises ``ValueError``: the output could not be told
    apart from a merged pair, which would silently corrupt the data.
    """
    syms: list = [index(s) for s in seq]
    clashes = set(syms).intersection(merges.values())
    if clashes:
        raise ValueError(
            f"input contains symbols reserved as merge IDs: {sorted(clashes)}"
        )

    n = len(syms)
    prev = list(range(-1, n - 1))
    nxt = list(range(1, n + 1))  # n marks the end

    # IDs increase in merge order, and a merge can only create pairs with later
    # IDs. Popping by (ID, position) therefore applies each merge in turn, left
    # to right, without rescanning the sequence for every merge.
    heap = [
        (merges[pair], i)
        for i, pair in enumerate(zip(syms, syms[1:]))
        if pair in merges
    ]
    heapq.heapify(heap)

    while heap:
        new_id, i = heapq.heappop(heap)
        j = nxt[i]
        if j == n or merges.get((syms[i], syms[j])) != new_id:
            continue  # stale: a neighbouring merge changed this pair

        before, after = prev[i], nxt[j]
        syms[i] = new_id
        syms[j] = None
        nxt[i] = after
        if after != n:
            prev[after] = i
            candidate = merges.get((new_id, syms[after]))
            if candidate is not None:
                heapq.heappush(heap, (candidate, i))
        if before != -1:
            candidate = merges.get((syms[before], new_id))
            if candidate is not None:
                heapq.heappush(heap, (candidate, before))

    return [s for s in syms if s is not None]
