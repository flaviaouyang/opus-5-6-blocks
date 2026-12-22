"""Numerically stable pairwise log-ratio (DPO) preference loss and gradients.

    z         = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))
    loss      = -log(sigmoid(z)) = log(1 + exp(-z))
    d_pi_win  = -beta * sigmoid(-z)
    d_pi_lose =  beta * sigmoid(-z)

The reference policy is frozen, so no gradients are returned for it.
"""

import math

__all__ = ["dpo_loss_and_grads"]


def _softplus_and_sigmoid(x: float) -> tuple[float, float]:
    """Return ``(log(1 + exp(x)), sigmoid(x))``.

    Only ever exponentiates ``-|x|``, so ``exp`` cannot overflow, and keeps full
    relative precision in the tail where both results tend to zero.
    """
    e = math.exp(-abs(x))
    if x > 0.0:
        return x + math.log1p(e), 1.0 / (1.0 + e)
    return math.log1p(e), e / (1.0 + e)


def dpo_loss_and_grads(
    pi_win: float,
    pi_lose: float,
    ref_win: float,
    ref_lose: float,
    beta: float,
) -> tuple[float, float, float]:
    """Compute the DPO loss for one preference pair and its exact gradients.

    Args:
        pi_win: Policy log-probability of the preferred response.
        pi_lose: Policy log-probability of the rejected response.
        ref_win: Reference log-probability of the preferred response.
        ref_lose: Reference log-probability of the rejected response.
        beta: Inverse-temperature scale on the log-ratio margin.

    Returns:
        ``(loss, d_pi_win, d_pi_lose)``. NaN inputs propagate to NaN outputs.
    """
    z = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))
    loss, sig_neg_z = _softplus_and_sigmoid(-z)
    grad = beta * sig_neg_z
    return loss, -grad, grad
