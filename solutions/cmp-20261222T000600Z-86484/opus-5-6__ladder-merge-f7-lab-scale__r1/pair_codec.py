"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merge rules. Each rule is ``((a, b), new_id)``.
encode(seq, merges) -> list[int]
    Apply learned rules, in order, to a single sequence.

Semantics
---------
* Pair frequency is the number of adjacent positions ``i`` with
  ``(seq[i], seq[i+1]) == pair``, summed over all sequences (standard BPE
  counting; overlapping occurrences such as the two ``(7, 7)`` in ``7 7 7``
  both count). Pairs never span sequence boundaries.
* The most frequent pair wins; ties go to the lexicographically smallest
  ``(a, b)`` tuple.
* New IDs start at ``max_id + 1`` where ``max_id`` is the largest token in the
  input, and increase by one per merge.
* A merge replaces non-overlapping occurrences scanning left to right, so
  ``7 7 7`` -> ``X 7``.
* Training stops early if no adjacent pair remains.

Training is incremental: identical sequences are deduplicated and weighted,
pair counts are updated only for sequences that contain the merged pair, and
the best pair is found via a lazily-invalidated heap.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Iterable, Sequence

__all__ = ["train_merges", "encode"]

Pair = tuple[int, int]
Merge = tuple[Pair, int]


def _merge_seq(seq: Sequence[int], a: int, b: int, new_id: int) -> list[int]:
    """Replace non-overlapping (a, b) occurrences left to right with new_id."""
    out: list[int] = []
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


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> list[Merge]:
    """Learn up to ``num_merges`` merge rules from ``seqs``.

    Returns a list of ``((a, b), new_id)`` in the order they were learned.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate identical sequences; weight = multiplicity.
    weights: Counter = Counter(tuple(s) for s in seqs)
    words: list[list[int]] = [list(w) for w in weights]
    freq: list[int] = [weights[w] for w in weights]

    max_id = max((t for w in words for t in w), default=-1)
    next_id = max_id + 1

    counts: Counter = Counter()             # pair -> weighted frequency
    where: dict[Pair, set[int]] = defaultdict(set)  # pair -> word indices
    for idx, w in enumerate(words):
        for p, c in _pair_counts(w).items():
            counts[p] += c * freq[idx]
            where[p].add(idx)

    heap: list[tuple[int, Pair]] = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: list[Merge] = []
    while len(merges) < num_merges:
        # Pop until the top entry reflects a live, current count.
        best = None
        while heap:
            neg_c, p = heap[0]
            if counts.get(p, 0) == -neg_c and -neg_c > 0:
                best = p
                break
            heapq.heappop(heap)
        if best is None:
            break  # no adjacent pairs left

        a, b = best
        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        changed: set[Pair] = set()
        for idx in list(where.get(best, ())):
            old = words[idx]
            new = _merge_seq(old, a, b, new_id)
            f = freq[idx]
            old_pc = _pair_counts(old)
            new_pc = _pair_counts(new)
            for p, c in old_pc.items():
                counts[p] -= c * f
                changed.add(p)
                if p not in new_pc:
                    where[p].discard(idx)
            for p, c in new_pc.items():
                counts[p] += c * f
                changed.add(p)
                where[p].add(idx)
            words[idx] = new

        for p in changed:
            c = counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                counts.pop(p, None)
                where.pop(p, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> list[int]:
    """Encode ``seq`` by applying ``merges`` in the order they were learned.

    This reproduces exactly the transformation applied during training.
    """
    out = list(seq)
    for (a, b), new_id in merges:
        if len(out) < 2:
            break
        out = _merge_seq(out, a, b, new_id)
    return out
