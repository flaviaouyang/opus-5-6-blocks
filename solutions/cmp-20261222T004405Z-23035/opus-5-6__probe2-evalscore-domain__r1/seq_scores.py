"""Exact-match and token-F1 scores over sequences of integers (e.g. token ids)."""

from collections import Counter
from collections.abc import Sequence
from math import fsum

__all__ = ["exact_match", "token_f1", "aggregate"]


def exact_match(pred: Sequence[int], ref: Sequence[int]) -> float:
    """Return 1.0 if the sequences are equal element by element, else 0.0.

    The container type is ignored, so ``[1, 2]`` matches ``(1, 2)``.
    """
    if len(pred) != len(ref):
        return 0.0
    return 1.0 if all(p == r for p, r in zip(pred, ref)) else 0.0


def token_f1(pred: Sequence[int], ref: Sequence[int]) -> float:
    """Return the F1 of the multiset overlap between the sequences.

    Two empty sequences score 1.0; exactly one empty sequence scores 0.0.
    """
    if len(pred) == 0 and len(ref) == 0:
        return 1.0
    overlap = (Counter(pred) & Counter(ref)).total()
    if overlap == 0:
        return 0.0
    p = overlap / len(pred)
    r = overlap / len(ref)
    return 2 * p * r / (p + r)


def aggregate(
    pairs: Sequence[tuple[Sequence[int], Sequence[int]]],
) -> dict[str, float]:
    """Return mean exact match ("em") and mean token F1 ("f1") over the pairs.

    Both values are 0.0 when ``pairs`` is empty.
    """
    n = len(pairs)
    if n == 0:
        return {"em": 0.0, "f1": 0.0}
    return {
        "em": fsum(exact_match(pred, ref) for pred, ref in pairs) / n,
        "f1": fsum(token_f1(pred, ref) for pred, ref in pairs) / n,
    }
