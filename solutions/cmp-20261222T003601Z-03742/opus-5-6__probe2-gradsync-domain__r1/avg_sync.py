"""Weighted gradient aggregation across workers with L2-norm clipping.

Pure Python (stdlib + math only).
"""

import math

__all__ = ["aggregate"]


def aggregate(vectors, weights, clip_norm):
    """Return the weighted mean of ``vectors``, clipped to L2 norm ``clip_norm``.

    Args:
        vectors: Non-empty list of equal-length lists of floats (one per worker).
        weights: List of non-negative floats, one per vector. Normalized to sum to 1.
        clip_norm: Maximum allowed L2 norm of the result. If the mean's norm
            exceeds it, the mean is rescaled so its norm equals ``clip_norm``.

    Returns:
        A new list of floats.

    Raises:
        ValueError: if ``vectors`` is empty, the vectors differ in length,
            ``len(weights) != len(vectors)``, or the weights sum to zero or less
            (a NaN sum is also rejected).
    """
    if not vectors:
        raise ValueError("vectors must be non-empty")
    dim = len(vectors[0])
    if any(len(v) != dim for v in vectors):
        raise ValueError("all vectors must have the same length")
    if len(weights) != len(vectors):
        raise ValueError(
            f"len(weights) ({len(weights)}) != len(vectors) ({len(vectors)})"
        )

    total = math.fsum(weights)
    # `not (total > 0)` also rejects NaN, which would slip past `total <= 0`.
    if not (total > 0):
        raise ValueError(f"weights must sum to a positive value, got {total}")

    norm_weights = [w / total for w in weights]

    # fsum gives an exactly-rounded sum per coordinate, so the result does not
    # depend on worker ordering or suffer cancellation error.
    mean = [
        math.fsum(w * v[i] for w, v in zip(norm_weights, vectors))
        for i in range(dim)
    ]

    # math.hypot over all coordinates avoids overflow/underflow from squaring.
    norm = math.hypot(*mean)
    if norm > clip_norm:
        scale = clip_norm / norm
        mean = [x * scale for x in mean]
    return mean
