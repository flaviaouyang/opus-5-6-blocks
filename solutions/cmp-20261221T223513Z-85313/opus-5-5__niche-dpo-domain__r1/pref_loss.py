"""Numerically stable DPO pairwise log-ratio preference loss and gradients.

Pure Python (stdlib ``math`` only).

    z         = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))
    loss      = -log(sigmoid(z)) = log(1 + exp(-z)) = softplus(-z)
    d_pi_win  = -beta * sigmoid(-z)
    d_pi_lose =  beta * sigmoid(-z)

``pi_*`` / ``ref_*`` are sequence log-probabilities under the trained policy and
the frozen reference policy. Gradients are taken w.r.t. ``pi_win`` and
``pi_lose`` only (the reference is frozen).
"""

import math

__all__ = ["dpo_loss_and_grads"]


def _softplus(x: float) -> float:
    """log(1 + exp(x)) without overflow: max(x, 0) + log1p(exp(-|x|))."""
    if math.isnan(x):
        return x
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def _sigmoid(x: float) -> float:
    """1 / (1 + exp(-x)) without overflow; exp() only ever sees a non-positive argument."""
    if math.isnan(x):
        return x
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def dpo_loss_and_grads(
    pi_win: float,
    pi_lose: float,
    ref_win: float,
    ref_lose: float,
    beta: float,
) -> tuple[float, float, float]:
    """Return ``(loss, d_loss/d_pi_win, d_loss/d_pi_lose)`` for one preference pair.

    Stable for arbitrarily large ``|z|``: for very positive ``z`` the loss and
    gradients smoothly underflow to 0; for very negative ``z`` the loss is
    ``~ -z`` and the gradients saturate at ``(-beta, +beta)``. Infinite ``z``
    yields the exact limits; NaN inputs propagate as NaN.
    """
    z = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))
    loss = _softplus(-z)
    s = _sigmoid(-z)  # = 1 - sigmoid(z), computed directly to avoid cancellation
    d_pi_win = -beta * s
    d_pi_lose = beta * s
    return loss, d_pi_win, d_pi_lose
