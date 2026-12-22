"""Weighted gradient aggregation across workers with L2-norm clipping.

Pure Python (stdlib + math only).
"""

import math


def aggregate(vectors, weights, clip_norm):
    """Return the weighted mean of ``vectors``, clipped to L2 norm ``clip_norm``.

    Args:
        vectors: Non-empty list of equal-length lists of floats (one per worker).
        weights: List of non-negative floats, one per vector. Normalized to sum to 1.
        clip_norm: Maximum allowed L2 norm of the result. If the mean's norm
            exceeds it, the mean is rescaled so its norm equals ``clip_norm``.

    Returns:
        list[float]: The (possibly clipped) weighted mean.

    Raises:
        ValueError: if ``vectors`` is empty, the vectors differ in length,
            ``len(weights) != len(vectors)``, or the weights sum to <= 0.
    """
    if not vectors:
        raise ValueError("vectors must be non-empty")
    if len(weights) != len(vectors):
        raise ValueError(
            "len(weights) (%d) != len(vectors) (%d)" % (len(weights), len(vectors))
        )

    dim = len(vectors[0])
    for i, v in enumerate(vectors):
        if len(v) != dim:
            raise ValueError(
                "vector %d has length %d, expected %d" % (i, len(v), dim)
            )

    total = math.fsum(weights)
    if not total > 0:  # also rejects NaN
        raise ValueError("weights must sum to a positive value, got %r" % (total,))

    norm_weights = [w / total for w in weights]

    # Weighted mean, accumulated per coordinate with fsum for accuracy.
    mean = [
        math.fsum(w * v[j] for w, v in zip(norm_weights, vectors))
        for j in range(dim)
    ]

    # hypot avoids intermediate overflow/underflow when squaring.
    norm = math.hypot(*mean) if mean else 0.0
    if norm > clip_norm and norm > 0:
        scale = clip_norm / norm
        mean = [x * scale for x in mean]

    return mean
