"""Iterative adjacent-pair merging (byte-pair encoding) over integer sequences.

    merges = train_merges([[1, 2, 3, 1, 2], [1, 2]], num_merges=10)
    # {(1, 2): 4, (3, 4): 5, (4, 5): 6}
    encode([3, 1, 2, 3], merges)
    # [5, 3]

Merges are a dict ``{(left, right): new_id}`` in the order they were learned.
"""

from array import array
from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush
from operator import index
from typing import Dict, Iterable, List, Tuple

Pair = Tuple[int, int]
Merges = Dict[Pair, int]

__all__ = ["train_merges", "encode"]


def train_merges(seqs: Iterable[Iterable[int]], num_merges: int) -> Merges:
    """Learn up to ``num_merges`` merges from ``seqs`` (which is not modified).

    Each step picks the most frequent adjacent pair, breaking ties by the
    lexicographically smallest pair, gives it the next ID (starting at the
    largest input ID + 1) and replaces its occurrences left to right without
    overlap. Pairs never span two sequences.

    Frequency counts every adjacent position, so ``[7, 7, 7]`` contains the pair
    ``(7, 7)`` twice even though only one merge can be applied to it.

    Stops early, returning fewer merges, once no adjacent pairs remain.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Identical sequences behave identically, so store each once with a weight.
    unique = Counter(tuple(map(index, seq)) for seq in seqs)
    max_id = max((max(seq) for seq in unique if seq), default=None)
    if max_id is None or num_merges == 0:
        return {}

    # All sequences share one doubly linked list. None marks both sequence
    # boundaries and tokens that have been absorbed into their left neighbour.
    ids: list = [None]
    weight = array("q", [0])
    for seq, n in unique.items():
        ids.extend(seq)
        ids.append(None)
        weight.extend([n] * (len(seq) + 1))
    prv = array("q", range(-1, len(ids) - 1))
    nxt = array("q", range(1, len(ids) + 1))

    counts: Dict[Pair, int] = defaultdict(int)
    # Left-token positions of each pair, ascending. Entries can go stale, so
    # they are re-checked on use.
    where: Dict[Pair, array] = defaultdict(lambda: array("q"))
    for i in range(len(ids) - 1):
        if ids[i] is not None and ids[i + 1] is not None:
            pair = (ids[i], ids[i + 1])
            counts[pair] += weight[i]
            where[pair].append(i)

    # A pair only gains occurrences in the step that creates its newest token;
    # after that its count can only fall. Heap entries are therefore upper
    # bounds, and correcting an entry when it is popped is sufficient.
    heap = [(-n, pair) for pair, n in counts.items()]
    heapify(heap)

    merges: Merges = {}
    while heap and len(merges) < num_merges:
        neg, pair = heappop(heap)
        n = counts[pair]
        if n != -neg:
            if n:
                heappush(heap, (-n, pair))
            else:
                del counts[pair], where[pair]
            continue

        a, b = pair
        new = max_id + 1 + len(merges)
        merges[pair] = new
        created = set()
        for i in where[pair]:
            j = nxt[i]
            if ids[i] != a or ids[j] != b:
                continue  # stale, or overlaps the merge just made
            p, q, w = prv[i], nxt[j], weight[i]
            left, right = ids[p], ids[q]
            if left is not None:
                counts[left, a] -= w
                counts[left, new] += w
                where[left, new].append(p)
                created.add((left, new))
            if right is not None:
                counts[b, right] -= w
                counts[new, right] += w
                where[new, right].append(i)
                created.add((new, right))
            ids[i], ids[j] = new, None
            nxt[i], prv[q] = q, i

        del counts[pair], where[pair]
        for made in created:
            if counts[made]:
                heappush(heap, (-counts[made], made))
            else:
                del counts[made], where[made]

    return merges


def encode(seq: Iterable[int], merges: Merges) -> List[int]:
    """Apply ``merges`` to ``seq`` in the order learned; return a new list.

    Gives the same result as replaying every merge in turn, but in
    O(n log n) regardless of how many merges there are. Priority comes from the
    merge IDs, so the dict's own ordering does not matter.
    """
    ids: list = [None, *map(index, seq), None]
    prv = list(range(-1, len(ids) - 1))
    nxt = list(range(1, len(ids) + 1))

    # (merge ID, position): earliest merge first, then leftmost occurrence.
    heap = []
    for i in range(len(ids) - 1):
        new = merges.get((ids[i], ids[i + 1]))
        if new is not None:
            heap.append((new, i))
    heapify(heap)

    while heap:
        new, i = heappop(heap)
        if ids[i] is None:
            continue
        j = nxt[i]
        if merges.get((ids[i], ids[j])) != new:
            continue  # stale: a neighbour was merged first
        p, q = prv[i], nxt[j]
        ids[i], ids[j] = new, None
        nxt[i], prv[q] = q, i
        for k, pair in ((p, (ids[p], new)), (i, (new, ids[q]))):
            merged = merges.get(pair)
            if merged is not None:
                heappush(heap, (merged, k))

    return [t for t in ids if t is not None]
