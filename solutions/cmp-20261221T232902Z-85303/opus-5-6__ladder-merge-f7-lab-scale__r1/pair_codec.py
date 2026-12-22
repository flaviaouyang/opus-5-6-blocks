"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merges. Each merge is ``((a, b), new_id)``,
    listed in the order it was learned. New IDs start at ``max_id + 1``, where
    ``max_id`` is the largest ID in ``seqs`` (or -1 if ``seqs`` holds no tokens,
    so IDs start at 0).

encode(seq, merges) -> list[int]
    Apply learned merges to a sequence, producing exactly the result of
    applying each merge in order, left to right without overlap.

Semantics
---------
* Pair frequency is the number of adjacent positions holding that pair, summed
  over all sequences. Pairs never span sequence boundaries. Overlapping
  occurrences each count, so ``[7, 7, 7]`` contributes 2 to ``(7, 7)``; this
  is the usual BPE convention. Applying the merge is still non-overlapping
  and left to right, so ``[7, 7, 7]`` becomes ``[X, 7]``.
* Ties on frequency go to the lexicographically smallest pair ``(a, b)``.
* Training stops early if no adjacent pairs are left (every sequence has
  length <= 1). It does not stop when the best count is 1.

Implementation
--------------
Identical input sequences are deduplicated and weighted by how often they
occur. Each sequence is held as a doubly linked list over a flat token array.
The code keeps, for every pair, its weighted count and the set of positions
where it starts. A max-heap with lazy invalidation picks the best pair. Each
merge only touches the positions where the merged pair occurs, so it is not a
full rescan of the corpus.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode"]


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Returns a list of ``((a, b), new_id)`` in the order the merges were learned.
    """
    if not isinstance(num_merges, int) or isinstance(num_merges, bool):
        raise TypeError("num_merges must be an int")
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate identical sequences and give each a weight.
    seq_weights: Counter = Counter(tuple(int(t) for t in s) for s in seqs)

    max_id = -1
    for s in seq_weights:
        if s:
            m = max(s)
            if m > max_id:
                max_id = m
    next_id = max_id + 1

    if num_merges == 0:
        return []

    # Put all sequences into one flat array of linked lists. Pairs cannot cross
    # sequence boundaries because the prev/next links stop there.
    tok: List[int] = []
    prv: List[int] = []
    nxt: List[int] = []
    wgt: List[int] = []  # weight of the sequence that owns each position
    for s, w in seq_weights.items():
        base = len(tok)
        n = len(s)
        for k, t in enumerate(s):
            tok.append(t)
            prv.append(base + k - 1 if k > 0 else -1)
            nxt.append(base + k + 1 if k < n - 1 else -1)
            wgt.append(w)

    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, Set[int]] = defaultdict(set)  # left positions of each pair
    for i in range(len(tok)):
        j = nxt[i]
        if j != -1:
            p = (tok[i], tok[j])
            counts[p] += wgt[i]
            where[p].add(i)

    heap: List[Tuple[int, Pair]] = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    def remove(p: Pair, i: int, w: int, touched: Set[Pair]) -> None:
        counts[p] -= w
        where[p].discard(i)
        touched.add(p)

    def add(p: Pair, i: int, w: int, touched: Set[Pair]) -> None:
        counts[p] += w
        where[p].add(i)
        touched.add(p)

    merges: List[Merge] = []
    DEAD = None  # marker for positions removed by a merge

    while len(merges) < num_merges:
        # Pop the best pair whose heap entry is still current.
        best = None
        while heap:
            negc, p = heapq.heappop(heap)
            c = counts.get(p, 0)
            if c > 0 and -negc == c:
                best = p
                break
        if best is None:
            break  # no adjacent pairs left

        a, b = best
        new = next_id
        next_id += 1
        merges.append((best, new))

        touched: Set[Pair] = set()
        # Ascending global positions give left-to-right order inside each
        # sequence. The new ID is fresh, so no merge in this pass creates
        # another (a, b) occurrence.
        for i in sorted(where[best]):
            # Skip positions that an earlier merge in this pass consumed or
            # rewrote (e.g. overlapping runs like a a a).
            if tok[i] != a:
                continue
            j = nxt[i]
            if j == -1 or tok[j] != b:
                continue
            w = wgt[i]
            h = prv[i]
            k = nxt[j]

            # Drop the pairs that are about to disappear.
            if h != -1:
                remove((tok[h], a), h, w, touched)
            remove((a, b), i, w, touched)
            if k != -1:
                remove((b, tok[k]), j, w, touched)

            # Merge j into i.
            tok[i] = new
            tok[j] = DEAD  # type: ignore[call-overload]
            nxt[i] = k
            if k != -1:
                prv[k] = i
            prv[j] = nxt[j] = -1

            # Add the pairs that now exist.
            if h != -1:
                add((tok[h], new), h, w, touched)
            if k != -1:
                add((new, tok[k]), i, w, touched)

        for p in touched:
            c = counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                counts.pop(p, None)
                where.pop(p, None)
        counts.pop(best, None)
        where.pop(best, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply ``merges`` (as returned by :func:`train_merges`) to ``seq``.

    The result matches applying every merge in order, each one left to right
    without overlap. The fast path is valid because a merge can only create
    pairs that contain its fresh ID, and every merge using that ID has a
    higher rank. So the lowest-ranked pair present only increases, and merges
    whose pair is absent can be skipped.
    """
    ranks: Dict[Pair, Tuple[int, int]] = {}
    for r, ((a, b), new) in enumerate(merges):
        p = (int(a), int(b))
        if p not in ranks:  # a duplicate pair would be a no-op later anyway
            ranks[p] = (r, int(new))

    out = [int(t) for t in seq]
    if not ranks:
        return out

    while len(out) >= 2:
        best = None
        for x, y in zip(out, out[1:]):
            rv = ranks.get((x, y))
            if rv is not None and (best is None or rv[0] < best[0]):
                best = rv
                best_pair = (x, y)
        if best is None:
            break
        a, b = best_pair
        new = best[1]
        merged: List[int] = []
        i, n = 0, len(out)
        while i < n:
            if i + 1 < n and out[i] == a and out[i + 1] == b:
                merged.append(new)
                i += 2
            else:
                merged.append(out[i])
                i += 1
        out = merged
    return out
