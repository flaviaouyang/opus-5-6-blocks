"""Iterative adjacent-pair merging for discrete integer streams.

Training repeatedly replaces the most frequent adjacent pair of symbols with a
new symbol ID, shortening the sequences while keeping the mapping invertible.

    merges = train_merges([[1, 2, 1, 2, 3]], num_merges=1)   # {(1, 2): 4}
    encode([3, 1, 2], merges)                                # [3, 4]

Conventions:
  * Frequency is the number of adjacent positions holding the pair, summed over
    all sequences. Overlaps count, so [7, 7, 7] contains (7, 7) twice even
    though only one non-overlapping merge can be applied to it.
  * Pairs never span two sequences.
  * Ties are broken by the smallest (left, right) tuple.
"""

from collections import defaultdict
from heapq import heapify, heappop, heappush
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

__all__ = ["train_merges", "encode"]

Pair = Tuple[int, int]


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> Dict[Pair, int]:
    """Learn up to ``num_merges`` merges from ``seqs``, which are not modified.

    Returns ``{(left, right): new_id}`` in the order learned, with IDs counting
    up from ``max_id + 1``. Fewer merges are returned if no pairs remain.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # All sequences share flat arrays, linked per sequence; -1 marks an end.
    # A merge keeps the left slot and kills the right one (symbol None), so
    # slot order always matches left-to-right order.
    syms: list = []
    prev: List[int] = []
    next_: List[int] = []
    for seq in seqs:
        start = len(syms)
        syms.extend(seq)
        end = len(syms)
        if end > start:
            prev.append(-1)
            prev.extend(range(start, end - 1))
            next_.extend(range(start + 1, end))
            next_.append(-1)

    merges: Dict[Pair, int] = {}
    if not syms:
        return merges
    next_id = max(syms) + 1

    # Each pair maps to the slots of its left symbol; the set size is its count.
    slots: Dict[Pair, Set[int]] = defaultdict(set)
    for i, j in enumerate(next_):
        if j != -1:
            slots[syms[i], syms[j]].add(i)

    # Counts of existing pairs only ever fall, so a heap entry is always an
    # upper bound and can be corrected lazily when it reaches the top.
    heap = [(-len(where), pair) for pair, where in slots.items()]
    heapify(heap)

    while heap and len(merges) < num_merges:
        neg_count, pair = heappop(heap)
        count = len(slots[pair])
        if count != -neg_count:
            if count:
                heappush(heap, (-count, pair))
            else:
                del slots[pair]
            continue

        new_id = next_id
        next_id += 1
        merges[pair] = new_id
        left, right = pair
        created: Set[Pair] = set()

        for i in sorted(slots.pop(pair)):
            j = next_[i]
            # Skip slots consumed by an overlapping merge, e.g. in [7, 7, 7].
            if syms[i] != left or j == -1 or syms[j] != right:
                continue
            before, after = prev[i], next_[j]

            if before != -1:
                old = (syms[before], left)
                if old != pair:
                    slots[old].discard(before)
                new = (syms[before], new_id)
                slots[new].add(before)
                created.add(new)
            if after != -1:
                old = (right, syms[after])
                if old != pair:
                    slots[old].discard(j)
                new = (new_id, syms[after])
                slots[new].add(i)
                created.add(new)
                prev[after] = i

            syms[i] = new_id
            syms[j] = None
            next_[i] = after

        for new in created:
            if slots[new]:
                heappush(heap, (-len(slots[new]), new))
            else:
                del slots[new]

    return merges


def encode(seq: Sequence[int], merges: Mapping[Pair, int]) -> List[int]:
    """Apply ``merges`` to ``seq`` in the order learned; returns a new list.

    Symbols unseen in training pass through unchanged, except that a symbol
    equal to one of the merge IDs raises ``ValueError``: it would be
    indistinguishable from a merged pair in the output.
    """
    syms: list = list(seq)
    clash = set(merges.values()).intersection(syms)
    if clash:
        raise ValueError(f"input symbol {min(clash)} collides with a merge ID")

    n = len(syms)
    prev = list(range(-1, n - 1))
    next_ = list(range(1, n)) + [-1] if n else []

    # IDs increase in learning order, and a merge can only enable merges with
    # higher IDs. Popping by (ID, slot) therefore applies each merge in full,
    # left to right, before the next one.
    heap = []
    for i in range(n - 1):
        new_id = merges.get((syms[i], syms[i + 1]))
        if new_id is not None:
            heap.append((new_id, i))
    heapify(heap)

    while heap:
        new_id, i = heappop(heap)
        j = next_[i]
        # Skip entries made stale by an earlier merge.
        if j == -1 or merges.get((syms[i], syms[j])) != new_id:
            continue
        before, after = prev[i], next_[j]
        syms[i] = new_id
        syms[j] = None
        next_[i] = after

        if before != -1:
            enabled = merges.get((syms[before], new_id))
            if enabled is not None:
                heappush(heap, (enabled, before))
        if after != -1:
            prev[after] = i
            enabled = merges.get((new_id, syms[after]))
            if enabled is not None:
                heappush(heap, (enabled, i))

    return [s for s in syms if s is not None]
