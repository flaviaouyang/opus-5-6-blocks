"""Dynamic loss scaling helpers for mixed-precision training (stdlib only)."""

import math


def unscale(grads, scale):
    """Divide every gradient by ``scale``.

    Returns ``(unscaled_grads, found_nonfinite)`` where ``found_nonfinite`` is
    True if any resulting element is NaN or +/-inf.
    """
    out = [g / scale for g in grads]
    found_nonfinite = any(not math.isfinite(g) for g in out)
    return out, found_nonfinite


def update_scale(scale, found_nonfinite, good_steps, growth_interval,
                 growth_factor, backoff_factor):
    """Compute the next loss scale and good-step counter.

    - Non-finite grads: back off the scale and reset the counter.
    - Otherwise: increment the counter; once it reaches ``growth_interval``,
      grow the scale and reset the counter.
    """
    if found_nonfinite:
        return scale * backoff_factor, 0
    good_steps += 1
    if good_steps == growth_interval:
        return scale * growth_factor, 0
    return scale, good_steps
