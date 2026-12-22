"""Iterative adjacent-pair merging (BPE-style) over integer sequences.

Public API
----------
train_merges(seqs, num_merges) -> list[((a, b), new_id)]
encode(seq, merges)            -> list[int]
decode(seq, merges)            -> list[int]   (inverse of encode)

Semantics
---------
* Pair frequency is the number of adjacent positions ``(seq[i], seq[i+1])``
  summed over all sequences (overlapping occurrences count, so ``[7, 7, 7]``
  contributes 2 to the pair ``(7, 7)``).  Pairs never span sequence boundaries.
* Ties on frequency are broken by the lexicographically smallest pair
  (tuple comparison: first element, then second).
* New IDs are ``max_id + 1, max_id + 2, ...`` where ``max_id`` is the largest
  token in the training data.
* Each merge replaces occurrences left-to-right without overlap, so
  ``[7, 7, 7]`` merged on ``(7, 7) -> 8`` becomes ``[8, 7]``.
* Training stops early if no adjacent pairs remain.
"""

from __future__ import annotations

import heapq
from collections import Counter
from typing import Iterable, List, Sequence, Tuple

Pair = Tuple[int, int]
Merge = Tuple[Pair, int]

__all__ = ["train_merges", "encode", "decode"]


def _merge(seq: Sequence[int], pair: Pair, new_id: int) -> List[int]:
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
    """Learn up to ``num_merges`` merges from ``seqs``.

    Returns an ordered list of ``((a, b), new_id)``; order is merge priority.
    The input sequences are not modified.
    """
    if not isinstance(num_merges, int) or num_merges < 0:
        raise ValueError("num_merges must be a non-negative int")

    # Deduplicate identical sequences; weight by multiplicity.  This is a large
    # win on word-level pretraining corpora and does not change any counts.
    weights: Counter = Counter()
    for s in seqs:
        t = tuple(s)
        for tok in t:
            if not isinstance(tok, int) or isinstance(tok, bool):
                raise TypeError(f"tokens must be ints, got {tok!r}")
        weights[t] += 1

    words: List[List[int]] = [list(t) for t in weights]
    freq: List[int] = [weights[t] for t in weights]

    all_tokens = [tok for w in words for tok in w]
    if not all_tokens or num_merges == 0:
        return []
    next_id = max(all_tokens) + 1

    # Global weighted pair counts, plus an index pair -> word ids containing it.
    counts: Counter = Counter()
    where: dict = {}
    for idx, w in enumerate(words):
        for p, c in _pair_counts(w).items():
            counts[p] += c * freq[idx]
            where.setdefault(p, set()).add(idx)

    # Max-heap via (-count, pair): heap order gives highest count, then the
    # lexicographically smallest pair.  Entries are lazily invalidated.
    heap = [(-c, p) for p, c in counts.items()]
    heapq.heapify(heap)

    merges: List[Merge] = []
    while len(merges) < num_merges and heap:
        neg_c, pair = heapq.heappop(heap)
        if counts.get(pair, 0) != -neg_c or neg_c == 0:
            continue  # stale entry

        new_id = next_id
        next_id += 1
        merges.append((pair, new_id))

        # Recount only the words that contain this pair.
        changed = set()
        for idx in where.pop(pair, ()):
            old = words[idx]
            new = _merge(old, pair, new_id)
            if len(new) == len(old):
                continue  # stale index entry; pair no longer present
            f = freq[idx]
            for p, c in _pair_counts(old).items():
                counts[p] -= c * f
                changed.add(p)
            for p, c in _pair_counts(new).items():
                counts[p] += c * f
                changed.add(p)
                where.setdefault(p, set()).add(idx)
            words[idx] = new

        for p in changed:
            c = counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, p))
            else:
                del counts[p]

    return merges


def encode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Apply learned ``merges`` to ``seq``.

    Produces exactly the result of applying every merge, in training order,
    to the whole sequence.  Implemented by repeatedly applying the
    lowest-rank pair present, which is equivalent because a merged pair can
    never reappear later (later merges only create brand-new IDs).

    Raises ValueError if ``seq`` contains IDs in the merge-ID range, since
    those would be indistinguishable from merged tokens.
    """
    out = list(seq)
    if not merges or len(out) < 2:
        return out

    first_new = merges[0][1]
    if any(tok >= first_new for tok in out):
        raise ValueError(
            f"input contains token IDs >= {first_new}, which collide with merge IDs"
        )

    ranks = {pair: (r, new_id) for r, (pair, new_id) in enumerate(merges)}
    while len(out) >= 2:
        best = None
        for p in zip(out, out[1:]):
            info = ranks.get(p)
            if info is not None and (best is None or info[0] < best[1][0]):
                best = (p, info)
        if best is None:
            break
        pair, (_, new_id) = best
        out = _merge(out, pair, new_id)
    return out


def decode(seq: Sequence[int], merges: Sequence[Merge]) -> List[int]:
    """Expand merged IDs back to the original base tokens."""
    expand = {new_id: pair for pair, new_id in merges}
    out: List[int] = []
    stack = list(reversed(seq))
    while stack:
        tok = stack.pop()
        pair = expand.get(tok)
        if pair is None:
            out.append(tok)
        else:
            stack.append(pair[1])
            stack.append(pair[0])
    return out
