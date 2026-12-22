"""Iterative adjacent-pair merging (BPE-style) for sequences of integers.

    >>> merges = train_merges([[1, 2, 1, 2, 3], [1, 2, 3]], 2)
    >>> merges
    {(1, 2): 4, (4, 3): 5}
    >>> encode([1, 2, 3, 1, 2], merges)
    [5, 4]

Conventions:

* Pair frequency counts every adjacent position, so ``[7, 7, 7]`` contains
  ``(7, 7)`` twice, even though only one non-overlapping merge fits.
* Pairs never span two sequences.
* Ties are broken by the numerically smallest ``(left, right)`` tuple.
"""

from heapq import heapify, heappop, heappush
from operator import index
from typing import Dict, Iterable, List, Tuple

Pair = Tuple[int, int]
Merges = Dict[Pair, int]

__all__ = ["train_merges", "encode"]


def train_merges(seqs: Iterable[Iterable[int]], num_merges: int) -> Merges:
    """Learn up to ``num_merges`` merges from ``seqs``.

    Returns ``{(left, right): new_id}`` in the order learned, with IDs running
    consecutively from ``max_id + 1``, where ``max_id`` is the largest value in
    ``seqs``. Fewer merges are returned if no adjacent pairs remain. The input
    is not modified.

    Pair counts are updated only around each merge site, so the corpus is not
    rescanned on every iteration.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # All sequences share one doubly linked list held in flat arrays; -1 marks
    # a sequence boundary. A merged token lives at its left part's position,
    # and the right part's position becomes None.
    tokens: list = []
    prev: List[int] = []
    next_: List[int] = []
    for seq in seqs:
        start = len(tokens)
        tokens.extend(map(index, seq))
        end = len(tokens)
        if end > start:
            prev.append(-1)
            prev.extend(range(start, end - 1))
            next_.extend(range(start + 1, end))
            next_.append(-1)

    merges: Merges = {}
    if not tokens:
        return merges
    new_id = max(tokens) + 1

    # Left positions of each pair, always in ascending order. Entries can go
    # stale and are checked on use; `counts` is always exact.
    positions: Dict[Pair, List[int]] = {}
    for i, j in enumerate(next_):
        if j != -1:
            positions.setdefault((tokens[i], tokens[j]), []).append(i)
    counts = {pair: len(where) for pair, where in positions.items()}

    # Max-heap by count, then smallest pair. Outdated entries are skipped.
    heap = [(-count, pair) for pair, count in counts.items()]
    heapify(heap)

    while heap and len(merges) < num_merges:
        neg_count, pair = heappop(heap)
        if counts.get(pair, 0) != -neg_count:
            continue

        left, right = pair
        merges[pair] = new_id
        changed = set()

        for i in positions.pop(pair):
            j = next_[i]
            if tokens[i] != left or j == -1 or tokens[j] != right:
                continue  # stale, or overlaps the merge just made
            before, after = prev[i], next_[j]

            if before != -1:
                old, new = (tokens[before], left), (tokens[before], new_id)
                counts[old] -= 1
                counts[new] = counts.get(new, 0) + 1
                positions.setdefault(new, []).append(before)
                changed.update((old, new))
            if after != -1:
                old, new = (right, tokens[after]), (new_id, tokens[after])
                counts[old] -= 1
                counts[new] = counts.get(new, 0) + 1
                positions.setdefault(new, []).append(i)
                changed.update((old, new))
                prev[after] = i

            tokens[i] = new_id
            tokens[j] = None
            next_[i] = after

        del counts[pair]
        changed.discard(pair)
        for other in changed:
            if counts[other]:
                heappush(heap, (-counts[other], other))
            else:
                del counts[other]
                positions.pop(other, None)
        new_id += 1

    return merges


def encode(seq: Iterable[int], merges: Merges) -> List[int]:
    """Apply ``merges`` (from :func:`train_merges`) to ``seq``.

    Equivalent to replaying every merge in the order learned, each one left to
    right without overlaps, but takes O(n log n) time however many merges
    there are. Returns a new list.

    Values not seen in training pass through unchanged, unless they equal a
    merge ID. The output would then be ambiguous, so ``ValueError`` is raised.
    """
    tokens: list = list(map(index, seq))
    collisions = set(merges.values()).intersection(tokens)
    if collisions:
        raise ValueError(
            f"input value {min(collisions)} is already used as a merge ID"
        )

    n = len(tokens)
    prev = list(range(-1, n - 1))
    next_ = list(range(1, n + 1))  # n marks the end

    # IDs increase in learned order, and a merge only creates pairs that have
    # higher IDs, so popping (id, position) replays the merges in order.
    heap = [
        (merges[pair], i)
        for i, pair in enumerate(zip(tokens, tokens[1:]))
        if pair in merges
    ]
    heapify(heap)

    while heap:
        new_id, i = heappop(heap)
        j = next_[i]
        if j == n or merges.get((tokens[i], tokens[j])) != new_id:
            continue  # one side was already consumed by another merge
        before, after = prev[i], next_[j]

        tokens[i] = new_id
        tokens[j] = None
        next_[i] = after

        if after < n:
            prev[after] = i
            merged = merges.get((new_id, tokens[after]))
            if merged is not None:
                heappush(heap, (merged, i))
        if before != -1:
            merged = merges.get((tokens[before], new_id))
            if merged is not None:
                heappush(heap, (merged, before))

    return [token for token in tokens if token is not None]
