"""Iterative adjacent-pair merging (byte-pair encoding) over integer sequences.

    merges = train_merges([[1, 2, 1, 2, 3]], num_merges=2)
    # {(1, 2): 4, (4, 3): 5}
    encode([1, 2, 3], merges)
    # [5]

``merges`` is a dict mapping each merged pair to its new ID, in training order.

Pair frequency is the number of adjacent positions holding the pair, so
overlapping occurrences all count: ``[7, 7, 7]`` contains ``(7, 7)`` twice, even
though only one merge can be applied there. Pairs never span two sequences.
"""

from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush
from operator import index
from typing import Dict, Iterable, List, Tuple

Pair = Tuple[int, int]
Merges = Dict[Pair, int]

__all__ = ["train_merges", "encode"]


def train_merges(seqs: Iterable[Iterable[int]], num_merges: int) -> Merges:
    """Learn up to ``num_merges`` merges from ``seqs``.

    Each step merges the most frequent adjacent pair (ties go to the
    lexicographically smallest) into the next ID, starting at ``max_id + 1``
    where ``max_id`` is the largest ID in ``seqs``. Returns fewer merges if no
    adjacent pairs remain. The input is not modified.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Identical sequences are stored once and weighted by their multiplicity.
    unique = Counter(tuple(map(index, seq)) for seq in seqs)

    # All sequences share one doubly linked list, with None before, between and
    # after them. Slots consumed by a merge are also set to None.
    tok: list = [None]
    weight = [0]
    for seq, n in unique.items():
        tok.extend(seq)
        tok.append(None)
        weight.extend([n] * (len(seq) + 1))
    prev = list(range(-1, len(tok) - 1))
    next_ = list(range(1, len(tok) + 1))

    counts: Dict[Pair, int] = defaultdict(int)
    # Left-hand slots of each pair. Entries may go stale, so they are rechecked
    # on use. All of a pair's slots are recorded in one left-to-right pass,
    # so each list is already in ascending order.
    slots: Dict[Pair, List[int]] = defaultdict(list)
    for i in range(len(tok) - 1):
        a, b = tok[i], tok[i + 1]
        if a is not None and b is not None:
            counts[a, b] += weight[i]
            slots[a, b].append(i)

    # One entry per live pair. Once a pair's creation pass is over, its count
    # can only fall, so an outdated entry is an overestimate: correct it when it
    # reaches the top. Tuple order gives highest count, then smallest pair.
    heap = [(-n, pair) for pair, n in counts.items()]
    heapify(heap)

    merges: Merges = {}
    new_id = max((t for t in tok if t is not None), default=-1) + 1

    while heap and len(merges) < num_merges:
        neg_count, pair = heappop(heap)
        count = counts[pair]
        if count != -neg_count:
            if count:
                heappush(heap, (-count, pair))
            else:
                del counts[pair], slots[pair]
            continue

        a, b = pair
        created = set()
        for i in slots.pop(pair):
            j = next_[i]
            if tok[i] != a or tok[j] != b:
                continue
            w = weight[i]
            p, q = prev[i], next_[j]
            left, right = tok[p], tok[q]

            tok[i], tok[j] = new_id, None
            next_[i], prev[q] = q, i

            if left is not None:
                counts[left, a] -= w
                counts[left, new_id] += w
                slots[left, new_id].append(p)
                created.add((left, new_id))
            if right is not None:
                counts[b, right] -= w
                counts[new_id, right] += w
                slots[new_id, right].append(i)
                created.add((new_id, right))

        del counts[pair]
        for new_pair in created:
            if counts[new_pair]:
                heappush(heap, (-counts[new_pair], new_pair))
            else:
                del counts[new_pair], slots[new_pair]

        merges[pair] = new_id
        new_id += 1

    return merges


def encode(seq: Iterable[int], merges: Merges) -> List[int]:
    """Apply ``merges`` to ``seq`` in training order and return a new list.

    Merges are ordered by their new ID, so the dict's own order is irrelevant.
    Encoding a training sequence reproduces its segmentation from training.
    """
    tok: list = [None, *map(index, seq), None]
    prev = list(range(-1, len(tok) - 1))
    next_ = list(range(1, len(tok) + 1))

    # Heap order is earliest merge first, then leftmost slot.
    heap = []
    for i in range(1, len(tok) - 2):
        merged = merges.get((tok[i], tok[i + 1]))
        if merged is not None:
            heap.append((merged, i))
    heapify(heap)

    while heap:
        new_id, i = heappop(heap)
        if tok[i] is None:
            continue
        j = next_[i]
        if merges.get((tok[i], tok[j])) != new_id:
            continue  # an earlier merge changed this slot or its neighbour
        p, q = prev[i], next_[j]
        tok[i], tok[j] = new_id, None
        next_[i], prev[q] = q, i

        for left in (p, i):
            merged = merges.get((tok[left], tok[next_[left]]))
            if merged is not None:
                heappush(heap, (merged, left))

    return [t for t in tok if t is not None]
