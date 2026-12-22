"""Iterative adjacent-pair merging for discrete integer streams.

``train_merges`` learns an ordered table of pair merges from a set of integer
sequences; ``encode`` applies that table to a sequence.

    >>> merges = train_merges([[1, 2, 1, 2, 3], [1, 2, 3]], 2)
    >>> merges
    {(1, 2): 4, (4, 3): 5}
    >>> encode([1, 2, 1, 2, 3], merges)
    [4, 5]

Definitions
-----------
* A pair's frequency is the number of adjacent positions holding it, so
  overlapping occurrences all count: ``[7, 7, 7]`` contains ``(7, 7)`` twice,
  although only one merge can be applied there. Pairs never span sequences.
* Frequency ties go to the lexicographically smallest ``(left, right)`` tuple.
* Merges are applied left to right without overlap: ``[7, 7, 7] -> [new, 7]``.
"""

import heapq
from collections import defaultdict
from operator import index
from typing import Dict, Iterable, List, Tuple

__all__ = ["train_merges", "encode"]

Pair = Tuple[int, int]
Merges = Dict[Pair, int]


def train_merges(seqs: Iterable[Iterable[int]], num_merges: int) -> Merges:
    """Learn up to ``num_merges`` merges from ``seqs``.

    Returns a dict mapping ``(left, right)`` to its new ID, in the order
    learned. IDs are consecutive from ``max_id + 1``, where ``max_id`` is the
    largest value in ``seqs``. Fewer merges are returned if no adjacent pairs
    remain. The input is not modified.

    Pair counts are updated incrementally, so each merge costs time
    proportional to the pair's occurrences rather than to the whole corpus.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # All sequences share one flat array, linked by index. -1 marks a sequence
    # boundary; a symbol of None marks a position absorbed by a merge.
    sym: list = []
    prev: List[int] = []
    nxt: List[int] = []
    for seq in seqs:
        start = len(sym)
        sym.extend(map(index, seq))
        end = len(sym)
        if end > start:
            prev.append(-1)
            prev.extend(range(start, end - 1))
            nxt.extend(range(start + 1, end))
            nxt.append(-1)

    merges: Merges = {}
    if not sym:
        return merges
    next_id = max(sym) + 1

    # counts is exact. positions may hold stale entries, which are checked
    # against sym before use.
    counts: Dict[Pair, int] = defaultdict(int)
    positions: Dict[Pair, List[int]] = defaultdict(list)
    for i, j in enumerate(nxt):
        if j != -1:
            pair = (sym[i], sym[j])
            counts[pair] += 1
            positions[pair].append(i)

    # Once a pair is on the heap its count can only fall, so heap entries are
    # upper bounds and can be corrected lazily when popped.
    heap = [(-count, pair) for pair, count in counts.items()]
    heapq.heapify(heap)

    while heap and len(merges) < num_merges:
        neg_count, pair = heapq.heappop(heap)
        count = counts[pair]
        if count != -neg_count:
            if count > 0:
                heapq.heappush(heap, (-count, pair))
            continue

        left, right = pair
        new_id = next_id
        next_id += 1
        merges[pair] = new_id
        created = set()

        for i in sorted(positions.pop(pair)):
            j = nxt[i]
            if sym[i] != left or j == -1 or sym[j] != right:
                continue  # stale, or overlapped by the merge just before it
            before, after = prev[i], nxt[j]

            counts[pair] -= 1
            if before != -1:
                counts[sym[before], left] -= 1
                new_pair = (sym[before], new_id)
                counts[new_pair] += 1
                positions[new_pair].append(before)
                created.add(new_pair)
            if after != -1:
                counts[right, sym[after]] -= 1
                new_pair = (new_id, sym[after])
                counts[new_pair] += 1
                positions[new_pair].append(i)
                created.add(new_pair)
                prev[after] = i

            sym[i] = new_id
            sym[j] = None
            nxt[i] = after

        del counts[pair]
        for new_pair in created:
            if counts[new_pair] > 0:
                heapq.heappush(heap, (-counts[new_pair], new_pair))

    return merges


def encode(seq: Iterable[int], merges: Merges) -> List[int]:
    """Encode ``seq`` with a table from ``train_merges``.

    The result is the same as applying every merge in the order learned, but
    takes O(n log n) time regardless of the number of merges. Values not seen
    in training pass through unchanged, except that a value equal to a merge ID
    raises ``ValueError``, since the output could not be decoded unambiguously.
    """
    sym: list = list(map(index, seq))
    clash = set(merges.values()).intersection(sym)
    if clash:
        raise ValueError(f"input contains reserved merge ID {min(clash)}")

    n = len(sym)
    prev = list(range(-1, n - 1))
    nxt = list(range(1, n)) + [-1] if n else []

    # Merge IDs increase in learned order, so (ID, position) order means
    # "earliest merge first, then left to right". A merge only creates pairs
    # that contain its own ID, and those can only match later merges.
    heap = []
    for i in range(n - 1):
        merged = merges.get((sym[i], sym[i + 1]))
        if merged is not None:
            heap.append((merged, i))
    heapq.heapify(heap)

    while heap:
        new_id, i = heapq.heappop(heap)
        j = nxt[i]
        if sym[i] is None or j == -1 or merges.get((sym[i], sym[j])) != new_id:
            continue  # an earlier merge consumed part of this pair
        before, after = prev[i], nxt[j]
        sym[i] = new_id
        sym[j] = None
        nxt[i] = after
        if after != -1:
            prev[after] = i
            merged = merges.get((new_id, sym[after]))
            if merged is not None:
                heapq.heappush(heap, (merged, i))
        if before != -1:
            merged = merges.get((sym[before], new_id))
            if merged is not None:
                heapq.heappush(heap, (merged, before))

    return [s for s in sym if s is not None]
