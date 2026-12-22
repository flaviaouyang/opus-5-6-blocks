"""Iterative adjacent-pair merging (byte-pair-encoding style) over integer sequences.

Training
--------
``train_merges(seqs, num_merges)`` repeatedly:

1. counts every adjacent pair ``(a, b)`` across all sequences (overlapping
   occurrences count, e.g. ``[7, 7, 7]`` contributes 2 to ``(7, 7)``),
2. picks the most frequent pair, breaking ties by the lexicographically
   smallest pair,
3. assigns it the next new ID (starting at ``max_id + 1`` where ``max_id`` is
   the largest ID in the input), and
4. replaces occurrences in every sequence with a single left-to-right,
   non-overlapping scan (``[7, 7, 7]`` -> ``[X, 7]``).

Training stops early if no adjacent pairs remain. It returns an
insertion-ordered ``dict`` mapping ``pair -> new_id``; order is merge rank.

Encoding
--------
``encode(seq, merges)`` gives exactly the same result as applying each merge,
in rank order, to the whole sequence with the same left-to-right
non-overlapping scan. Running ``encode`` on a training sequence reproduces the
sequence that training ended with.

Implementation notes
--------------------
* Training de-duplicates identical input sequences and weights them by count,
  and updates pair statistics incrementally: each step only touches the
  sequences that contain the chosen pair. The arg-max is a lazy max-heap
  keyed on ``(-count, pair)``, which yields the smallest pair among ties.
* Encoding runs in ``O(n log n)`` using a doubly linked list and a heap keyed
  on ``(rank, position)``, instead of rescanning the sequence once per merge.
"""

from __future__ import annotations

import heapq
import operator
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple, Union

__all__ = ["train_merges", "encode"]

Pair = Tuple[int, int]
Merges = Dict[Pair, int]
MergesLike = Union[Mapping[Pair, int], Iterable[Tuple[Pair, int]]]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _as_int_tuple(seq: Iterable[int]) -> Tuple[int, ...]:
    """Coerce *seq* to a tuple of Python ints (accepts e.g. numpy ints)."""
    out = []
    for x in seq:
        if isinstance(x, bool):
            raise TypeError(f"sequence elements must be integers, got bool {x!r}")
        try:
            out.append(operator.index(x))
        except TypeError:
            raise TypeError(
                f"sequence elements must be integers, got {type(x).__name__} {x!r}"
            ) from None
    return tuple(out)


def _pair_counts(seq: Sequence[int]) -> Counter:
    return Counter(zip(seq, seq[1:]))


def _merge_seq(seq: Sequence[int], pair: Pair, new_id: int) -> Tuple[int, ...]:
    """Replace occurrences of *pair* with *new_id*, scanning left to right
    without overlaps."""
    a, b = pair
    out = []
    i, n = 0, len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return tuple(out)


def _normalize_merges(merges: MergesLike) -> Dict[Pair, Tuple[int, int]]:
    """Return ``pair -> (rank, new_id)``; rank is the merge's position in order.

    If a pair is listed more than once only its first occurrence matters
    (after it's applied, the pair no longer occurs), so later ones are dropped.
    """
    items = merges.items() if isinstance(merges, Mapping) else merges
    table: Dict[Pair, Tuple[int, int]] = {}
    for rank, (pair, new_id) in enumerate(items):
        a, b = pair
        key = (operator.index(a), operator.index(b))
        if key not in table:
            table[key] = (rank, operator.index(new_id))
    return table


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_merges(seqs: Iterable[Iterable[int]], num_merges: int) -> Merges:
    """Learn up to *num_merges* pair merges from *seqs*.

    Returns an insertion-ordered dict ``{(a, b): new_id}``; iteration order is
    merge order and the IDs are ``max_id + 1, max_id + 2, ...``. Fewer than
    *num_merges* entries come back if the sequences run out of adjacent pairs.
    """
    num_merges = operator.index(num_merges)
    if num_merges < 0:
        raise ValueError(f"num_merges must be non-negative, got {num_merges}")

    # De-duplicate identical sequences; weight by multiplicity.
    freq: Dict[Tuple[int, ...], int] = {}
    max_id = None
    for s in seqs:
        t = _as_int_tuple(s)
        if t:
            m = max(t)
            if max_id is None or m > max_id:
                max_id = m
        freq[t] = freq.get(t, 0) + 1

    merges: Merges = {}
    if num_merges == 0 or max_id is None:
        return merges

    words: List[Tuple[int, ...]] = list(freq)
    counts: List[int] = [freq[w] for w in words]

    # Global pair statistics and an inverted index pair -> word indices.
    stats: Dict[Pair, int] = {}
    where: Dict[Pair, set] = {}
    for i, (w, c) in enumerate(zip(words, counts)):
        for p, k in _pair_counts(w).items():
            stats[p] = stats.get(p, 0) + k * c
            where.setdefault(p, set()).add(i)

    # Lazy max-heap: smallest (-count, pair) == highest count, then smallest pair.
    heap = [(-v, p) for p, v in stats.items()]
    heapq.heapify(heap)

    next_id = max_id + 1
    while len(merges) < num_merges:
        best = None
        while heap:
            neg, p = heapq.heappop(heap)
            if stats.get(p) == -neg:  # entry is current
                best = p
                break
        if best is None:
            break  # no adjacent pairs left anywhere

        new_id = next_id
        next_id += 1
        merges[best] = new_id

        delta: Dict[Pair, int] = {}
        for i in where.pop(best, ()):
            w, c = words[i], counts[i]
            new_w = _merge_seq(w, best, new_id)
            if len(new_w) == len(w):
                continue
            old_pc, new_pc = _pair_counts(w), _pair_counts(new_w)
            for q, k in old_pc.items():
                d = new_pc.get(q, 0) - k
                if d:
                    delta[q] = delta.get(q, 0) + d * c
                if q not in new_pc and q != best:
                    s = where.get(q)
                    if s is not None:
                        s.discard(i)
            for q, k in new_pc.items():
                if q not in old_pc:
                    delta[q] = delta.get(q, 0) + k * c
                    where.setdefault(q, set()).add(i)
            words[i] = new_w

        for q, d in delta.items():
            if not d:
                continue
            v = stats.get(q, 0) + d
            if v > 0:
                stats[q] = v
                heapq.heappush(heap, (-v, q))
            else:
                stats.pop(q, None)
                where.pop(q, None)

        # Every occurrence of `best` was merged away.
        assert best not in stats

    return merges


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #
def encode(seq: Iterable[int], merges: MergesLike) -> List[int]:
    """Apply *merges* (in order) to *seq* and return the merged token list.

    *merges* is the dict returned by :func:`train_merges`, or any iterable of
    ``((a, b), new_id)`` in merge order.
    """
    table = _normalize_merges(merges)
    toks: List[Union[int, None]] = list(_as_int_tuple(seq))
    n = len(toks)
    if n < 2 or not table:
        return toks  # type: ignore[return-value]

    # Doubly linked list over positions; dead positions hold None.
    nxt = list(range(1, n + 1))  # n == end sentinel
    prv = list(range(-1, n - 1))  # -1 == start sentinel

    heap = []
    for i in range(n - 1):
        info = table.get((toks[i], toks[i + 1]))
        if info is not None:
            heap.append((info[0], i))
    heapq.heapify(heap)

    # Pop by (rank, position): all occurrences of the lowest-rank pair are
    # handled left to right before any higher rank, which reproduces the
    # sequential "one left-to-right scan per merge" semantics. Pairs created
    # by a merge are queued only if their rank is later than the current one,
    # since earlier (or same-rank) passes would already have finished.
    while heap:
        rank, i = heapq.heappop(heap)
        left = toks[i]
        if left is None:
            continue
        j = nxt[i]
        if j >= n:
            continue
        info = table.get((left, toks[j]))
        if info is None or info[0] != rank:
            continue  # stale entry

        new_id = info[1]
        toks[i] = new_id
        toks[j] = None
        k = nxt[j]
        nxt[i] = k
        if k < n:
            prv[k] = i

        h = prv[i]
        if h >= 0:
            info = table.get((toks[h], new_id))
            if info is not None and info[0] > rank:
                heapq.heappush(heap, (info[0], h))
        if k < n:
            info = table.get((new_id, toks[k]))
            if info is not None and info[0] > rank:
                heapq.heappush(heap, (info[0], i))

    return [t for t in toks if t is not None]
