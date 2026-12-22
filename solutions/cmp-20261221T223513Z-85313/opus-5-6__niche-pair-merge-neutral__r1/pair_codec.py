"""Iterative adjacent-pair merging for sequences of integer symbols.

``train_merges`` learns merge rules from a corpus; ``encode`` applies them.

Merges are a dict ``{(left, right): new_id}`` whose insertion order is the
order in which the rules were learned, and therefore the order they apply in.

Pair frequency counts every adjacent position, so ``[7, 7, 7]`` contains
``(7, 7)`` twice even though only one non-overlapping merge fits.
"""

from collections import defaultdict
from heapq import heapify, heappop, heappush
from typing import Dict, List, Sequence, Tuple

Pair = Tuple[int, int]
Merges = Dict[Pair, int]

__all__ = ["train_merges", "encode"]


def train_merges(seqs: Sequence[Sequence[int]], num_merges: int) -> Merges:
    """Learn up to ``num_merges`` merge rules from ``seqs``.

    Each step merges the most frequent adjacent pair, breaking ties by the
    lexicographically smallest pair. New IDs start at ``max_id + 1``, where
    ``max_id`` is the largest symbol in ``seqs``. Pairs never span two
    sequences. Fewer rules are returned if no adjacent pairs remain.

    ``seqs`` is not modified.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # All sequences live in one flat array, threaded as doubly linked lists so
    # that a merge is O(1). -1 marks a sequence boundary.
    syms: List[int] = []
    prev: List[int] = []
    nxt: List[int] = []
    for seq in seqs:
        start = len(syms)
        syms.extend(seq)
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

    counts: Dict[Pair, int] = defaultdict(int)
    # Start positions of each pair. Entries may go stale; they are re-checked
    # before use.
    positions: Dict[Pair, List[int]] = defaultdict(list)
    for i, j in enumerate(nxt):
        if j != -1:
            pair = (syms[i], syms[j])
            counts[pair] += 1
            positions[pair].append(i)

    # Ordered by highest count, then smallest pair. Every count change pushes
    # a fresh entry, so entries that disagree with `counts` can be dropped.
    heap = [(-count, pair) for pair, count in counts.items()]
    heapify(heap)

    while heap and len(merges) < num_merges:
        neg_count, pair = heappop(heap)
        if counts.get(pair, 0) != -neg_count:
            continue

        left, right = pair
        new_id = next_id
        next_id += 1
        merges[pair] = new_id
        changed = set()

        for i in sorted(positions.pop(pair)):
            j = nxt[i]
            if syms[i] != left or j == -1 or syms[j] != right:
                continue  # stale, or overlaps the merge just made
            before, after = prev[i], nxt[j]

            if before != -1:
                old, new = (syms[before], left), (syms[before], new_id)
                counts[old] -= 1
                counts[new] += 1
                positions[new].append(before)
                changed.update((old, new))
            if after != -1:
                old, new = (right, syms[after]), (new_id, syms[after])
                counts[old] -= 1
                counts[new] += 1
                positions[new].append(i)
                changed.update((old, new))
                prev[after] = i

            syms[i] = new_id
            nxt[i] = after
            nxt[j] = -1  # unlink j so stale positions pointing at it fail

        # No occurrence survives, and later merges cannot recreate the pair.
        del counts[pair]
        changed.discard(pair)
        for other in changed:
            if counts[other] > 0:
                heappush(heap, (-counts[other], other))
            else:
                del counts[other]
                positions.pop(other, None)

    return merges


def encode(seq: Sequence[int], merges: Merges) -> List[int]:
    """Apply ``merges`` to ``seq`` in learned order and return a new list.

    Raises ``ValueError`` if ``seq`` already contains an ID assigned to a
    merge, since the output could not then be decoded unambiguously.
    """
    syms = list(seq)
    clash = set(merges.values()).intersection(syms)
    if clash:
        raise ValueError(f"seq contains reserved merge ID {min(clash)}")

    n = len(syms)
    prev = list(range(-1, n - 1))
    nxt = list(range(1, n + 1))  # n marks the end
    alive = [True] * n
    rules = list(merges.items())
    ranks = {pair: rank for rank, (pair, _) in enumerate(rules)}

    # Popping by (rank, position) applies rules in order, each left to right.
    # A merge only creates pairs containing its new ID, which only later rules
    # can use, so no rule is ever revisited.
    heap = [
        (ranks[pair], i)
        for i, pair in enumerate(zip(syms, syms[1:]))
        if pair in ranks
    ]
    heapify(heap)

    while heap:
        rank, i = heappop(heap)
        pair, new_id = rules[rank]
        j = nxt[i]
        if not alive[i] or j == n or (syms[i], syms[j]) != pair:
            continue  # stale, or overlaps an earlier merge

        syms[i] = new_id
        alive[j] = False
        before, after = prev[i], nxt[j]
        nxt[i] = after
        if after < n:
            prev[after] = i
            new_rank = ranks.get((new_id, syms[after]))
            if new_rank is not None:
                heappush(heap, (new_rank, i))
        if before >= 0:
            new_rank = ranks.get((syms[before], new_id))
            if new_rank is not None:
                heappush(heap, (new_rank, before))

    return [sym for sym, keep in zip(syms, alive) if keep]
