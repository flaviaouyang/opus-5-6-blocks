"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Training
--------
``train_merges(seqs, num_merges)`` repeatedly:
  1. counts every adjacent pair ``(a, b)`` across all sequences (pairs inside
     a run such as ``x x x`` are counted at each position, i.e. twice);
  2. picks the most frequent pair, breaking ties by the lexicographically
     smallest ``(a, b)``;
  3. assigns it the next new ID, starting at ``max_id + 1`` where ``max_id`` is
     the largest ID in the input;
  4. replaces occurrences left-to-right, non-overlapping
     (``x x x`` with merge ``(x, x) -> y`` becomes ``y x``).

Training stops early if no adjacent pairs remain. The result is a dict
``{(a, b): new_id}`` in merge order (dicts preserve insertion order).

Encoding
--------
``encode(seq, merges)`` applies the merges in training order with the same
left-to-right non-overlapping rule, so encoding a training sequence reproduces
its final training-time segmentation.

Implementation notes: identical sequences are deduplicated and weighted, and
pair counts are maintained incrementally with a lazy max-heap, so each merge
only touches sequences that actually contain the chosen pair.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merges = Dict[Pair, int]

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


def _validate(seq: Iterable[int]) -> List[int]:
    out = list(seq)
    for t in out:
        if not isinstance(t, int) or isinstance(t, bool):
            raise TypeError(f"sequence elements must be ints, got {t!r}")
    return out


def train_merges(seqs: Iterable[Sequence[int]], num_merges: int) -> Merges:
    """Learn up to ``num_merges`` pair merges from ``seqs``.

    Returns an insertion-ordered dict mapping ``(a, b)`` -> new token ID.
    """
    if not isinstance(num_merges, int) or num_merges < 0:
        raise ValueError("num_merges must be a non-negative int")

    # Deduplicate identical sequences; weight by multiplicity.
    word_freq: Counter = Counter(tuple(_validate(s)) for s in seqs)
    words: List[List[int]] = [list(w) for w in word_freq]
    freqs: List[int] = [word_freq[w] for w in word_freq]

    all_ids = [t for w in words for t in w]
    if not all_ids or num_merges == 0:
        return {}
    next_id = max(all_ids) + 1

    pair_counts: Dict[Pair, int] = defaultdict(int)
    where: Dict[Pair, set] = defaultdict(set)  # pair -> word indices (may be stale)
    for wi, w in enumerate(words):
        f = freqs[wi]
        for p in zip(w, w[1:]):
            pair_counts[p] += f
            where[p].add(wi)

    # Max-heap via (-count, pair): ties resolve to the smallest pair.
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: Merges = {}
    while len(merges) < num_merges:
        # Pop until we find an entry that matches the current count.
        best = None
        while heap:
            neg_c, p = heapq.heappop(heap)
            if pair_counts.get(p, 0) == -neg_c and -neg_c > 0:
                best = p
                break
        if best is None:
            break  # no pairs left

        new_id = next_id
        next_id += 1
        merges[best] = new_id

        changed: Dict[Pair, None] = {}
        for wi in sorted(where.pop(best, ())):
            old = words[wi]
            new = _merge_seq(old, best, new_id)
            if len(new) == len(old):
                continue  # stale index entry
            f = freqs[wi]
            for p in zip(old, old[1:]):
                pair_counts[p] -= f
                changed[p] = None
            for p in zip(new, new[1:]):
                pair_counts[p] += f
                where[p].add(wi)
                changed[p] = None
            words[wi] = new

        pair_counts.pop(best, None)
        for p in changed:
            c = pair_counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                pair_counts.pop(p, None)

    return merges


def encode(seq: Sequence[int], merges: Merges) -> List[int]:
    """Encode ``seq`` by applying ``merges`` in their (training) order.

    Equivalent to applying each merge sequentially, but only does work for
    merges whose pair is actually present: at each step it applies the
    earliest-learned merge among pairs currently in the sequence. (A merge
    can only consume IDs that existed before it, so skipping absent merges
    never changes the result.)
    """
    tokens = _validate(seq)
    if not merges:
        return tokens
    rank = {p: r for r, p in enumerate(merges)}
    while len(tokens) >= 2:
        present = {p for p in zip(tokens, tokens[1:]) if p in rank}
        if not present:
            break
        pair = min(present, key=rank.__getitem__)
        tokens = _merge_seq(tokens, pair, merges[pair])
    return tokens
