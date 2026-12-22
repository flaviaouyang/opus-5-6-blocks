"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Training
--------
``train_merges(seqs, num_merges)`` repeatedly:

1. counts every adjacent pair ``(seq[i], seq[i+1])`` across all sequences
   (occurrences are counted at every position, so ``[7, 7, 7]`` contributes
   2 to the count of ``(7, 7)``, the standard BPE convention);
2. picks the most frequent pair, breaking ties by the lexicographically
   smallest ``(a, b)`` tuple;
3. assigns it the next unused ID (the first merge gets ``max_id + 1`` where
   ``max_id`` is the largest token in the input; ``0`` if the input has no
   tokens);
4. replaces every non-overlapping occurrence, scanning left to right
   (``[7, 7, 7]`` -> ``[X, 7]``).

Training stops early if no adjacent pairs remain.

Merges are returned as an ordered list ``[((a, b), new_id), ...]``.

Encoding
--------
``encode(seq, merges)`` applies the learned merges to a new sequence. It
repeatedly merges the pair present in the sequence with the lowest merge rank,
which produces exactly the same result as replaying the merges in training
order (so encoding a training sequence reproduces its trained form).

Implementation notes
--------------------
Training deduplicates identical sequences (weighting by multiplicity), keeps
incremental pair counts, an index from pair -> sequences containing it, and a
lazily invalidated max-heap. Each merge only touches sequences that contain
the chosen pair, rather than rescanning the whole corpus.
"""

from __future__ import annotations

import heapq
import operator
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple, Union

__all__ = ["train_merges", "encode"]

Pair = Tuple[int, int]
MergeList = List[Tuple[Pair, int]]
MergesLike = Union[Iterable[Tuple[Pair, int]], Mapping[Pair, int]]


def _as_ids(seq: Iterable[int]) -> List[int]:
    """Normalise a sequence to a list of plain Python ints (accepts numpy ints)."""
    out = []
    for t in seq:
        if isinstance(t, bool):
            raise TypeError("token IDs must be integers, not bool")
        out.append(operator.index(t))
    return out


def _merge_pair(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair`` scanning left to right."""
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


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> MergeList:
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Returns an ordered list of ``((a, b), new_id)``; fewer than ``num_merges``
    entries are returned if the corpus runs out of adjacent pairs.
    """
    num_merges = operator.index(num_merges)
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate identical sequences; each unique sequence carries a weight.
    uniq = Counter(tuple(_as_ids(s)) for s in seqs)
    words: List[List[int]] = [list(w) for w in uniq]
    weights: List[int] = list(uniq.values())

    max_id = max((t for w in words for t in w), default=-1)
    next_id = max_id + 1

    counts: Dict[Pair, int] = {}
    where: Dict[Pair, Set[int]] = {}
    for idx, w in enumerate(words):
        wt = weights[idx]
        for p, c in _pair_counts(w).items():
            counts[p] = counts.get(p, 0) + c * wt
            where.setdefault(p, set()).add(idx)

    # Max-heap via negated counts; tuple ordering breaks ties by smallest pair.
    # Entries are lazily invalidated: an entry is live only if its count
    # matches the current count.
    heap = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: MergeList = []
    while len(merges) < num_merges and heap:
        neg_c, pair = heapq.heappop(heap)
        if counts.get(pair, 0) != -neg_c:
            continue  # stale entry

        new_id = next_id
        next_id += 1
        merges.append((pair, new_id))

        changed: Set[Pair] = set()
        for idx in where.pop(pair, ()):
            w = words[idx]
            before = _pair_counts(w)
            if pair not in before:
                continue  # stale index entry
            new_w = _merge_pair(w, pair, new_id)
            after = _pair_counts(new_w)
            words[idx] = new_w
            wt = weights[idx]
            for p in before.keys() | after.keys():
                delta = (after.get(p, 0) - before.get(p, 0)) * wt
                if delta:
                    c = counts.get(p, 0) + delta
                    if c:
                        counts[p] = c
                    else:
                        del counts[p]
                    changed.add(p)
                if p in after and p != pair:
                    where.setdefault(p, set()).add(idx)

        # A left-to-right merge removes every occurrence of ``pair``.
        counts.pop(pair, None)
        changed.discard(pair)
        for p in changed:
            c = counts.get(p)
            if c:
                heapq.heappush(heap, (-c, p))

    return merges


def _rank_table(merges: MergesLike) -> Dict[Pair, Tuple[int, int]]:
    items = merges.items() if isinstance(merges, Mapping) else merges
    table: Dict[Pair, Tuple[int, int]] = {}
    for rank, (pair, new_id) in enumerate(items):
        a, b = pair
        key = (operator.index(a), operator.index(b))
        table.setdefault(key, (rank, operator.index(new_id)))
    return table


def encode(seq: Sequence[int], merges: MergesLike) -> List[int]:
    """Apply learned ``merges`` (as returned by ``train_merges``) to ``seq``.

    ``merges`` may also be a mapping ``{(a, b): new_id}`` whose iteration
    order is the merge order.
    """
    ranks = _rank_table(merges)
    ids = _as_ids(seq)
    while len(ids) >= 2:
        best = None
        for p in zip(ids, ids[1:]):
            r = ranks.get(p)
            if r is not None and (best is None or r[0] < best[0][0]):
                best = (r, p)
        if best is None:
            break
        (_, new_id), pair = best
        ids = _merge_pair(ids, pair, new_id)
    return ids
