"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> dict[(int, int), int]
    Learn up to ``num_merges`` merge rules from a corpus of integer sequences.

encode(seq, merges) -> list[int]
    Apply learned merge rules to a single integer sequence.

Semantics
---------
* New IDs start at ``max_id + 1`` where ``max_id`` is the largest token in the
  training corpus, and increase by one per merge. Each new ID is therefore
  also the merge's rank (training order).
* At each step the most frequent adjacent pair is chosen. Frequency is the
  total number of adjacent occurrences across all sequences, counting
  overlapping occurrences (``[7, 7, 7]`` contributes 2 to ``(7, 7)``), as in
  standard BPE. Ties go to the lexicographically smallest pair ``(a, b)``.
* The chosen pair is replaced in every sequence by a single left-to-right scan
  with non-overlapping matches (``[7, 7, 7] -> [new, 7]``).
* Training stops early if no adjacent pairs remain.
* ``encode`` applies merges in exactly the training order, so encoding a
  training sequence reproduces the sequence training ended with.

Implementation notes
--------------------
Identical sequences are deduplicated and weighted. Pair counts are maintained
incrementally: each merge only rescans the sequences that contain the merged
pair (found via a pair -> sequence-index map), and the best pair is selected
from a lazily-invalidated max-heap. Stdlib only.
"""

from __future__ import annotations

import heapq
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

__all__ = ["train_merges", "encode"]

Pair = Tuple[int, int]


def _merge_pair(seq: Sequence[int], a: int, b: int, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of (a, b), scanning left to right."""
    out: List[int] = []
    append = out.append
    n = len(seq)
    last = n - 1
    i = 0
    while i < n:
        if i < last and seq[i] == a and seq[i + 1] == b:
            append(new_id)
            i += 2
        else:
            append(seq[i])
            i += 1
    return out


def _pair_counts(seq: Sequence[int]) -> Counter:
    return Counter(zip(seq, seq[1:]))


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> Dict[Pair, int]:
    """Learn merge rules.

    Args:
        seqs: Iterable of integer sequences (the training corpus).
        num_merges: Maximum number of merges to learn (>= 0).

    Returns:
        Insertion-ordered dict mapping ``(a, b)`` -> new token ID, in training
        order. May contain fewer than ``num_merges`` entries if the corpus runs
        out of adjacent pairs.
    """
    if isinstance(num_merges, bool) or not isinstance(num_merges, int):
        raise TypeError("num_merges must be an int")
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate identical sequences; each unique sequence carries a weight.
    weighted = Counter(tuple(s) for s in seqs)
    words: List[List[int]] = [list(w) for w in weighted]
    freqs: List[int] = [weighted[w] for w in weighted]

    max_id = max((max(w) for w in words if w), default=-1)
    next_id = max_id + 1

    # counts[p]: weighted corpus frequency of pair p (only pairs with count > 0).
    # where[p]:  indices of unique sequences that currently contain p.
    counts: Dict[Pair, int] = {}
    where: Dict[Pair, set] = {}
    for idx, (w, f) in enumerate(zip(words, freqs)):
        for p, c in _pair_counts(w).items():
            counts[p] = counts.get(p, 0) + c * f
            where.setdefault(p, set()).add(idx)

    # Max-heap keyed on (-count, pair): pops highest count, then smallest pair.
    # Entries go stale when counts change; a fresh entry is pushed on every
    # change and stale ones are discarded on pop.
    heap = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: Dict[Pair, int] = {}
    while len(merges) < num_merges:
        best = None
        while heap:
            neg_c, p = heapq.heappop(heap)
            if counts.get(p) == -neg_c:
                best = p
                break
        if best is None:
            break  # no adjacent pairs left anywhere

        a, b = best
        new_id = next_id
        next_id += 1
        merges[best] = new_id

        changed = set()
        for idx in where.pop(best):
            old_w = words[idx]
            new_w = _merge_pair(old_w, a, b, new_id)
            words[idx] = new_w
            f = freqs[idx]
            old = _pair_counts(old_w)
            new = _pair_counts(new_w)
            for p in old.keys() | new.keys():
                d = new.get(p, 0) - old.get(p, 0)
                if d:
                    counts[p] = counts.get(p, 0) + d * f
                    changed.add(p)
                if p in new:
                    where.setdefault(p, set()).add(idx)
                else:
                    s = where.get(p)
                    if s is not None:
                        s.discard(idx)

        for p in changed:
            c = counts[p]
            if c == 0:
                del counts[p]
                where.pop(p, None)
            else:
                heapq.heappush(heap, (-c, p))

    return merges


def encode(seq: Sequence[int], merges: Mapping[Pair, int]) -> List[int]:
    """Encode one integer sequence with merges from :func:`train_merges`.

    Merges are applied in training order (ascending new ID). Rather than
    scanning once per merge rule, each round applies the lowest-ranked merge
    that is both present in the sequence and later than the previously applied
    one, which is equivalent to sequential application but only touches the
    merges that actually fire.
    """
    ids = list(seq)
    if not merges:
        return ids
    last_applied = None
    while len(ids) >= 2:
        best = None
        best_id = None
        for p in set(zip(ids, ids[1:])):
            nid = merges.get(p)
            if nid is None:
                continue
            if last_applied is not None and nid <= last_applied:
                continue
            if best_id is None or nid < best_id:
                best, best_id = p, nid
        if best is None:
            break
        ids = _merge_pair(ids, best[0], best[1], best_id)
        last_applied = best_id
    return ids
