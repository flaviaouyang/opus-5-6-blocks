"""Dynamic scale control: unscale values and adapt the scale to overflow."""

import math


def unscale(grads, scale) -> tuple[list[float], bool]:
    """Divide every element of ``grads`` by ``scale``.

    Returns ``(values, found_nonfinite)``, where the flag is True when any
    resulting element is NaN or infinite. A zero ``scale`` raises
    ZeroDivisionError if ``grads`` is non-empty.
    """
    values = [g / scale for g in grads]
    return values, any(not math.isfinite(v) for v in values)


def update_scale(
    scale,
    found_nonfinite,
    good_steps,
    growth_interval,
    growth_factor,
    backoff_factor,
) -> tuple[float, int]:
    """Return ``(new_scale, new_good_steps)`` after one step.

    A non-finite step backs the scale off and resets the counter. Otherwise
    the counter advances, and on reaching ``growth_interval`` the scale grows
    and the counter resets.
    """
    if found_nonfinite:
        return scale * backoff_factor, 0
    good_steps += 1
    if good_steps == growth_interval:
        return scale * growth_factor, 0
    return scale, good_steps
