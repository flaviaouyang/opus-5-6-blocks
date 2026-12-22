"""Weighted gradient aggregation across workers, with L2-norm clipping.

Pure Python (stdlib + math only).
"""

import math

__all__ = ["aggregate"]


def aggregate(vectors, weights, clip_norm):
    """Return the weighted mean of ``vectors``, clipped to L2 norm ``clip_norm``.

    Args:
        vectors: Non-empty list of equal-length lists of floats (one per worker).
        weights: Non-negative floats, one per vector. Normalized to sum to 1.
        clip_norm: Maximum allowed L2 norm of the result. If the mean's norm
            exceeds it, the mean is rescaled so its norm equals ``clip_norm``.

    Raises:
        ValueError: if ``vectors`` is empty, the vectors differ in length,
            ``len(weights) != len(vectors)``, any weight is negative, the
            weights sum to zero or less (or to a non-finite value), or
            ``clip_norm`` is negative or NaN.
    """
    if not vectors:
        raise ValueError("vectors must be non-empty")

    dim = len(vectors[0])
    if any(len(v) != dim for v in vectors):
        raise ValueError("all vectors must have the same length")

    if len(weights) != len(vectors):
        raise ValueError(
            "len(weights) (%d) != len(vectors) (%d)" % (len(weights), len(vectors))
        )

    if any(w < 0 for w in weights):
        raise ValueError("weights must be non-negative")

    total = math.fsum(weights)
    # `not total > 0` also rejects NaN.
    if not total > 0 or not math.isfinite(total):
        raise ValueError("weights must sum to a positive finite value")

    if not clip_norm >= 0:  # also rejects NaN
        raise ValueError("clip_norm must be non-negative")

    norm_weights = [w / total for w in weights]

    # fsum per coordinate for accurate accumulation across many workers.
    mean = [
        math.fsum(w * v[j] for w, v in zip(norm_weights, vectors))
        for j in range(dim)
    ]

    # hypot scales internally, so it avoids overflow/underflow for extreme values.
    norm = math.hypot(*mean)
    if norm > clip_norm:
        if math.isinf(norm):
            # Can't rescale an infinite vector meaningfully; fail loudly rather
            # than silently produce NaNs (inf * 0).
            raise ValueError("aggregated vector has infinite norm; cannot clip")
        scale = clip_norm / norm
        mean = [x * scale for x in mean]

    return mean
