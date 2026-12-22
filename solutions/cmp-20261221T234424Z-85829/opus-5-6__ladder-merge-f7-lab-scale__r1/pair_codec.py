"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merges. Each entry is ``((a, b), new_id)`` in the
    order the merges were learned. New IDs start at ``max_id + 1`` where
    ``max_id`` is the largest ID appearing in ``seqs`` (``-1`` if ``seqs`` holds
    no IDs, so the first new ID is ``0``).

encode(seq, merges) -> list[int]
    Apply learned merges to a sequence. The result is identical to applying
    every merge, in training order, as a full left-to-right non-overlapping pass.

Semantics
---------
* Pair frequency is the number of adjacent positions ``i`` with
  ``(seq[i], seq[i+1]) == (a, b)``, summed over all sequences. Overlapping
  occurrences are all counted (``[7, 7, 7]`` contributes 2 to ``(7, 7)``),
  matching the standard BPE statistic.
* The winning pair has the highest frequency; ties go to the lexicographically
  smallest ``(a, b)`` tuple.
* Merging scans left to right and replaces each non-overlapping occurrence, so
  ``[7, 7, 7]`` with merge ``(7, 7) -> 9`` becomes ``[9, 7]``.
* Training stops early if no adjacent pairs remain.
* Sequences never merge across their boundaries.

Implementation notes
--------------------
Training deduplicates identical input sequences (weighting them by
multiplicity), keeps a global pair-count table plus an inverted index from pair
to the sequences that contain it, and uses a lazily-invalidated max-heap to
select the best pair. Each merge only touches the sequences that contain the
chosen pair, so the cost per merge scales with the affected data rather than
the full corpus.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple, Union

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]
Merges = Union[Sequence[Merge], Mapping[Pair, int]]

__all__ = ["train_merges", "encode"]


def _merge_pair(seq: Sequence[int], a: int, b: int, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``(a, b)`` left to right."""
    out: List[int] = []
    i = 0
    n = len(seq)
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


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> List[Merge]:
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Returns a list of ``((a, b), new_id)`` in the order they were learned.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate sequences; identical sequences evolve identically.
    weights: Counter = Counter()
    max_id = -1
    for s in seqs:
        t = tuple(int(x) for x in s)
        if t:
            m = max(t)
            if m > max_id:
                max_id = m
        if len(t) >= 2:  # length-0/1 sequences never contribute pairs
            weights[t] += 1

    words: List[List[int]] = [list(t) for t in weights]
    freqs: List[int] = [weights[t] for t in weights]
    del weights

    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, set] = defaultdict(set)
    for wid, (w, f) in enumerate(zip(words, freqs)):
        for p, c in _pair_counts(w).items():
            counts[p] += c * f
            where[p].add(wid)

    # Max-heap keyed by (-count, a, b): highest count, then smallest pair.
    heap = [(-c, p[0], p[1]) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: List[Merge] = []
    next_id = max_id + 1

    while len(merges) < num_merges:
        # Pop until we find an entry matching the current count (lazy deletion).
        best = None
        while heap:
            neg_c, a, b = heapq.heappop(heap)
            cur = counts.get((a, b), 0)
            if cur > 0 and cur == -neg_c:
                best = (a, b)
                break
        if best is None:
            break

        a, b = best
        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        touched: Dict[Pair, None] = {}
        for wid in where.pop(best, ()):
            old = words[wid]
            new = _merge_pair(old, a, b, new_id)
            if len(new) == len(old):
                continue  # stale index entry
            f = freqs[wid]
            before = _pair_counts(old)
            after = _pair_counts(new)
            for p, c in before.items():
                d = after.get(p, 0) - c
                if d:
                    counts[p] += d * f
                    touched[p] = None
            for p, c in after.items():
                if p not in before:
                    counts[p] += c * f
                    where[p].add(wid)
                    touched[p] = None
            words[wid] = new

        for p in touched:
            c = counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p[0], p[1]))
            else:
                del counts[p]
                # Indexed sequences no longer contain p; drop the entry.
                where.pop(p, None)

    return merges


def encode(seq: Sequence[int], merges: Merges) -> List[int]:
    """Encode ``seq`` by applying ``merges`` (as returned by ``train_merges``).

    ``merges`` may be the list from ``train_merges`` or a ``{(a, b): new_id}``
    mapping. Merges are applied in order of their new ID, which is equivalent
    to applying each merge as a full pass in training order: a pair created by
    merge ``k`` always contains ID ``new_id_k`` and so can only match a later
    merge.
    """
    if isinstance(merges, Mapping):
        ranks: Dict[Pair, int] = dict(merges)
    else:
        ranks = {tuple(p): nid for p, nid in merges}  # type: ignore[misc]

    out = [int(x) for x in seq]
    while len(out) >= 2:
        best = None
        best_id = None
        for p in zip(out, out[1:]):
            nid = ranks.get(p)
            if nid is not None and (best_id is None or nid < best_id):
                best, best_id = p, nid
        if best is None:
            break
        out = _merge_pair(out, best[0], best[1], best_id)
    return out
