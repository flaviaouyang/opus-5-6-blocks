"""Weighted averaging of station state estimates, with L2 norm clipping."""

import math


def aggregate(vectors, weights, clip_norm):
    """Return the weighted mean of ``vectors``, clipped to L2 norm ``clip_norm``.

    Weights are normalized to sum to 1. The clip applies to the combined mean,
    not to the individual vectors.

    Raises ValueError if ``vectors`` is empty, the vectors differ in length,
    ``len(weights) != len(vectors)``, or the weights do not have a positive sum.
    """
    if not vectors:
        raise ValueError("vectors must not be empty")
    if len(weights) != len(vectors):
        raise ValueError(
            f"got {len(weights)} weights for {len(vectors)} vectors"
        )
    dim = len(vectors[0])
    if any(len(v) != dim for v in vectors):
        raise ValueError("vectors must all have the same length")

    total = math.fsum(weights)
    if not total > 0:  # also rejects NaN
        raise ValueError("weights must have a positive sum")

    shares = [w / total for w in weights]
    mean = [
        math.fsum(s * x for s, x in zip(shares, column))
        for column in zip(*vectors)
    ]

    norm = math.hypot(*mean)
    if norm > clip_norm:
        scale = clip_norm / norm
        mean = [x * scale for x in mean]
    return mean
