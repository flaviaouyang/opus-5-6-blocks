"""Scores for predicted integer sequences against reference sequences."""

from collections import Counter
from collections.abc import Sequence


def exact_match(pred: Sequence[int], ref: Sequence[int]) -> float:
    """Return 1.0 if the sequences are equal element by element, else 0.0.

    The container type is ignored, so ``[1, 2]`` matches ``(1, 2)``.
    """
    return float(len(pred) == len(ref) and all(p == r for p, r in zip(pred, ref)))


def token_f1(pred: Sequence[int], ref: Sequence[int]) -> float:
    """Return the F1 of the multiset overlap between the sequences.

    Order is ignored. Two empty sequences score 1.0.
    """
    if not len(pred) and not len(ref):
        return 1.0
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if overlap == 0:
        return 0.0
    p = overlap / len(pred)
    r = overlap / len(ref)
    return 2 * p * r / (p + r)


def aggregate(pairs: list[tuple[Sequence[int], Sequence[int]]]) -> dict[str, float]:
    """Return the mean exact match ("em") and mean token F1 ("f1") over pairs.

    Both values are 0.0 for an empty list.
    """
    if not pairs:
        return {"em": 0.0, "f1": 0.0}
    n = len(pairs)
    return {
        "em": sum(exact_match(pred, ref) for pred, ref in pairs) / n,
        "f1": sum(token_f1(pred, ref) for pred, ref in pairs) / n,
    }
