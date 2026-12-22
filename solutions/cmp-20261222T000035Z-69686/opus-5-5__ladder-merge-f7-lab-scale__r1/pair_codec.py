"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[tuple[tuple[int, int], int]]
    Learn up to ``num_merges`` merges. Each merge is ``((left, right), new_id)``,
    in the order learned. New IDs start at ``max_id + 1`` where ``max_id`` is the
    largest ID in ``seqs`` (``-1`` if ``seqs`` holds no tokens, so IDs start at 0).

encode(seq, merges) -> list[int]
    Apply learned merges to a sequence, producing exactly the result of applying
    each merge in training order.

Semantics
---------
* Pair frequency counts every adjacent position across all sequences, including
  overlapping ones (``[a, a, a]`` contributes 2 to ``(a, a)``).
* Ties on frequency are broken by the lexicographically smallest ``(left, right)``.
* A merge replaces non-overlapping occurrences scanned left to right
  (``[a, a, a]`` -> ``[X, a]``).
* Training stops early if no adjacent pairs remain.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode"]


def _merge_seq(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
    """Replace non-overlapping occurrences of ``pair`` left-to-right."""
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


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> List[Merge]:
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    # Deduplicate identical sequences; weight by multiplicity.
    uniq: Counter = Counter(tuple(int(t) for t in s) for s in seqs)
    words: List[List[int]] = [list(w) for w in uniq]
    freqs: List[int] = list(uniq.values())

    max_id = max((max(w) for w in words if w), default=-1)
    next_id = max_id + 1

    # Global pair counts and inverted index pair -> word indices containing it.
    counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, Set[int]] = defaultdict(set)
    for wi, w in enumerate(words):
        f = freqs[wi]
        for p, c in _pair_counts(w).items():
            counts[p] += c * f
            where[p].add(wi)

    # Max-heap on count, min on pair for tie-break; stale entries skipped lazily.
    heap = [(-c, p) for p, c in counts.items() if c > 0]
    heapq.heapify(heap)

    merges: List[Merge] = []
    while len(merges) < num_merges:
        best = None
        while heap:
            negc, p = heap[0]
            if counts.get(p, 0) == -negc and -negc > 0:
                best = p
                break
            heapq.heappop(heap)
        if best is None:
            break
        heapq.heappop(heap)

        new_id = next_id
        next_id += 1
        merges.append((best, new_id))

        touched: Dict[Pair, None] = {}
        for wi in list(where.get(best, ())):
            old = words[wi]
            new = _merge_seq(old, best, new_id)
            if len(new) == len(old):
                continue
            f = freqs[wi]
            old_pc = _pair_counts(old)
            new_pc = _pair_counts(new)
            for p, c in old_pc.items():
                counts[p] -= c * f
                touched[p] = None
                if p not in new_pc:
                    where[p].discard(wi)
            for p, c in new_pc.items():
                counts[p] += c * f
                touched[p] = None
                where[p].add(wi)
            words[wi] = new

        for p in touched:
            c = counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                counts.pop(p, None)
                where.pop(p, None)

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply ``merges`` to ``seq``.

    Uses lowest-rank-first merging, which is equivalent to applying merges
    sequentially in training order: a merge only creates adjacencies involving
    its new (higher) ID, so no earlier-ranked pair can reappear.
    """
    ranks: Dict[Pair, Tuple[int, int]] = {}
    for r, (pair, new_id) in enumerate(merges):
        ranks.setdefault((int(pair[0]), int(pair[1])), (r, int(new_id)))

    out = [int(t) for t in seq]
    while len(out) >= 2:
        best = None
        for p in zip(out, out[1:]):
            rk = ranks.get(p)
            if rk is not None and (best is None or rk[0] < best[1][0]):
                best = (p, rk)
        if best is None:
            break
        out = _merge_seq(out, best[0], best[1][1])
    return out


if __name__ == "__main__":  # minimal self-test against a naive reference
    import random

    def naive(seqs, k):
        seqs = [list(s) for s in seqs]
        nid = max((max(s) for s in seqs if s), default=-1) + 1
        res = []
        for _ in range(k):
            c = Counter()
            for s in seqs:
                c.update(zip(s, s[1:]))
            if not c:
                break
            m = max(c.values())
            p = min(q for q, v in c.items() if v == m)
            res.append((p, nid))
            seqs = [_merge_seq(s, p, nid) for s in seqs]
            nid += 1
        return res, seqs

    rng = random.Random(0)
    for _ in range(300):
        data = [[rng.randrange(4) for _ in range(rng.randrange(0, 15))]
                for _ in range(rng.randrange(0, 8))]
        k = rng.randrange(0, 20)
        ref, ref_seqs = naive(data, k)
        got = train_merges(data, k)
        assert got == ref, (data, k, got, ref)
        assert [encode(s, got) for s in data] == ref_seqs
    assert train_merges([[1, 1, 1]], 5) == [((1, 1), 2), ((2, 1), 3)]
    print("ok")
