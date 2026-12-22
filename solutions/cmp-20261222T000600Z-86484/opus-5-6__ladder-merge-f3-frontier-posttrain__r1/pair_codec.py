"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

API
---
train_merges(seqs, num_merges) -> dict[tuple[int, int], int]
    Learn up to ``num_merges`` merges. The result maps each merged pair to its
    new ID; insertion order is merge order, and new IDs are consecutive
    starting at ``max_id + 1`` (``max_id`` = largest ID in ``seqs``, or -1 if
    ``seqs`` contains no tokens).

encode(seq, merges) -> list[int]
    Apply learned merges to a sequence. Produces exactly the same output as
    replaying the merges one by one in training order.

Semantics
---------
* Pair frequency is the number of adjacent positions ``(s[i], s[i+1])`` across
  all sequences (overlapping occurrences count, e.g. ``[7, 7, 7]`` contributes
  2 to ``(7, 7)``), as in standard BPE.
* Ties on frequency are broken by the lexicographically smallest pair.
* A merge replaces non-overlapping occurrences scanning left to right, so
  ``[7, 7, 7]`` merged on ``(7, 7)`` becomes ``[new, 7]``.
* Merges never cross sequence boundaries.
* Training stops early if no adjacent pairs remain.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

Pair = Tuple[int, int]

__all__ = ["train_merges", "encode"]


def _merge(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair`` left to right."""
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


def _as_int_tuple(seq: Iterable[int]) -> Tuple[int, ...]:
    t = tuple(seq)
    for x in t:
        if not isinstance(x, int) or isinstance(x, bool):
            raise TypeError(f"sequence elements must be int, got {type(x).__name__}")
    return t


def train_merges(seqs: Iterable[Iterable[int]], num_merges: int) -> Dict[Pair, int]:
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Uses incremental pair counts (only sequences containing the chosen pair are
    re-scanned) and a lazy max-heap, with identical sequences deduplicated and
    weighted, so cost scales with the amount of text each merge touches rather
    than the whole corpus.
    """
    if not isinstance(num_merges, int) or isinstance(num_merges, bool):
        raise TypeError("num_merges must be an int")
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate identical sequences; weight = multiplicity.
    uniq = Counter(_as_int_tuple(s) for s in seqs)
    words: List[List[int]] = [list(w) for w in uniq]
    weights: List[int] = list(uniq.values())

    max_id = max((max(w) for w in words if w), default=-1)
    next_id = max_id + 1

    counts: Dict[Pair, int] = {}
    where: Dict[Pair, set] = defaultdict(set)  # pair -> indices of words containing it
    for idx, (w, wt) in enumerate(zip(words, weights)):
        for p, c in _pair_counts(w).items():
            counts[p] = counts.get(p, 0) + c * wt
            where[p].add(idx)

    # Min-heap on (-count, pair) => highest count, then lexicographically smallest pair.
    # Entries are lazily invalidated: valid iff count matches counts[pair].
    heap = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: Dict[Pair, int] = {}
    for _ in range(num_merges):
        best = None
        while heap:
            neg_c, p = heapq.heappop(heap)
            if counts.get(p) == -neg_c:
                best = p
                break
        if best is None:
            break  # no adjacent pairs left anywhere

        merges[best] = next_id
        touched = set()
        for idx in where.pop(best):
            w, wt = words[idx], weights[idx]
            old = _pair_counts(w)
            new_w = _merge(w, best, next_id)
            new = _pair_counts(new_w)
            words[idx] = new_w
            for p, c in old.items():
                counts[p] -= c * wt
                touched.add(p)
                if p not in new:
                    s = where.get(p)
                    if s is not None:
                        s.discard(idx)
            for p, c in new.items():
                counts[p] = counts.get(p, 0) + c * wt
                where[p].add(idx)
                touched.add(p)

        for p in touched:
            c = counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                del counts[p]
                where.pop(p, None)
        next_id += 1

    return merges


def encode(seq: Iterable[int], merges: Mapping[Pair, int]) -> List[int]:
    """Apply ``merges`` (as returned by :func:`train_merges`) to ``seq``.

    Repeatedly merges the present pair with the earliest merge rank (smallest
    new ID). Since a merge's output ID only appears in later-ranked pairs, this
    is equivalent to replaying every merge in training order.
    """
    ids = list(_as_int_tuple(seq))
    inf = float("inf")
    while len(ids) >= 2:
        pair = min(zip(ids, ids[1:]), key=lambda p: merges.get(p, inf))
        new_id = merges.get(pair)
        if new_id is None:
            break
        ids = _merge(ids, pair, new_id)
    return ids
