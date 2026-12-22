"""Iterative adjacent-pair merging (byte-pair-encoding style) over integers.

    merges = train_merges([[1, 2, 3, 1, 2]], num_merges=1)   # {(1, 2): 4}
    encode([3, 1, 2], merges)                                # [3, 4]

``merges`` is a dict mapping ``(left, right) -> new_id`` in the order the
merges were learned, so ``new_id`` doubles as the merge priority.
"""

from __future__ import annotations

import heapq
from array import array
from collections import defaultdict
from operator import index
from typing import Dict, Iterable, List, Tuple

Pair = Tuple[int, int]
Merges = Dict[Pair, int]

__all__ = ["train_merges", "encode"]

_END = -1  # "no neighbour" marker in the prev/next link arrays


def train_merges(seqs: Iterable[Iterable[int]], num_merges: int) -> Merges:
    """Learn up to ``num_merges`` merges from ``seqs``.

    Each step picks the most frequent adjacent pair (ties go to the
    lexicographically smallest pair), gives it the next free ID starting at
    ``max_id + 1``, and replaces its occurrences left to right without overlap.

    Every adjacent position counts towards frequency, so ``[7, 7, 7]`` contains
    ``(7, 7)`` twice even though only one merge can be applied. Pairs never span
    two sequences. Pairs that occur only once are still eligible; training stops
    early only when no adjacent pairs are left. The inputs are not modified.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # All sequences live in one flat list. Doubly linked positions let a merge
    # touch only its neighbours instead of rescanning the corpus.
    ids: list = []
    prev = array("q")
    nxt = array("q")
    for seq in seqs:
        start = len(ids)
        ids.extend(index(tok) for tok in seq)
        end = len(ids)
        if end > start:
            prev.append(_END)
            prev.extend(range(start, end - 1))
            nxt.extend(range(start + 1, end))
            nxt.append(_END)

    merges: Merges = {}
    if not ids:
        return merges

    # counts is always exact. positions may hold stale entries, which are
    # checked on use.
    counts: Dict[Pair, int] = defaultdict(int)
    positions: Dict[Pair, array] = defaultdict(lambda: array("q"))
    for i, j in enumerate(nxt):
        if j != _END:
            pair = (ids[i], ids[j])
            counts[pair] += 1
            positions[pair].append(i)

    # One heap entry per pair. Once a pair is pushed its count can only fall, so
    # a stale entry sorts too early, never too late, and is corrected when popped.
    heap = [(-count, pair) for pair, count in counts.items()]
    heapq.heapify(heap)

    new_id = max(ids) + 1
    while heap and len(merges) < num_merges:
        neg_count, pair = heapq.heappop(heap)
        count = counts[pair]
        if count != -neg_count:
            if count:
                heapq.heappush(heap, (-count, pair))
            else:
                del counts[pair], positions[pair]
            continue

        left, right = pair
        created = set()
        # Position lists are built by left-to-right scans, and a pair only gains
        # positions during the scan that creates it, so they are already sorted.
        for i in positions.pop(pair):
            j = nxt[i]
            if ids[i] != left or j == _END or ids[j] != right:
                continue  # stale, or overlapped by the previous merge

            before, after = prev[i], nxt[j]
            counts[pair] -= 1
            ids[i] = new_id
            ids[j] = None
            nxt[i] = after

            if before != _END:
                counts[ids[before], left] -= 1
                fresh = (ids[before], new_id)
                counts[fresh] += 1
                positions[fresh].append(before)
                created.add(fresh)
            if after != _END:
                prev[after] = i
                counts[right, ids[after]] -= 1
                fresh = (new_id, ids[after])
                counts[fresh] += 1
                positions[fresh].append(i)
                created.add(fresh)

        del counts[pair]
        for fresh in created:
            if counts[fresh]:
                heapq.heappush(heap, (-counts[fresh], fresh))
            else:
                del counts[fresh], positions[fresh]

        merges[pair] = new_id
        new_id += 1

    return merges


def encode(seq: Iterable[int], merges: Merges) -> List[int]:
    """Apply ``merges`` (from :func:`train_merges`) to ``seq``; return a new list.

    The result is the same as replaying every merge in learned order, but takes
    O(n log n) regardless of how many merges there are. IDs not seen in training
    pass through unchanged, provided they do not collide with the merged IDs.
    """
    ids: list = [index(tok) for tok in seq]
    n = len(ids)
    prev = list(range(-1, n - 1))
    nxt = list(range(1, n + 1))
    if n:
        nxt[-1] = _END

    # Ordered by (merge ID, position): earliest-learned merge first, then left
    # to right. A merge only creates pairs containing its own new ID, and those
    # always have later IDs, so popping in this order replays training order.
    heap = []
    for i in range(n - 1):
        merged = merges.get((ids[i], ids[i + 1]))
        if merged is not None:
            heap.append((merged, i))
    heapq.heapify(heap)

    while heap:
        merged, i = heapq.heappop(heap)
        j = nxt[i]
        if ids[i] is None or j == _END or merges.get((ids[i], ids[j])) != merged:
            continue  # stale: a token here was consumed by an earlier merge

        before, after = prev[i], nxt[j]
        ids[i] = merged
        ids[j] = None
        nxt[i] = after

        if before != _END:
            candidate = merges.get((ids[before], merged))
            if candidate is not None:
                heapq.heappush(heap, (candidate, before))
        if after != _END:
            prev[after] = i
            candidate = merges.get((merged, ids[after]))
            if candidate is not None:
                heapq.heappush(heap, (candidate, i))

    return [tok for tok in ids if tok is not None]
