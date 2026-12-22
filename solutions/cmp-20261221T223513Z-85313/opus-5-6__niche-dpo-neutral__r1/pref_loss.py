"""Numerically stable pairwise log-ratio preference (DPO) loss with exact gradients.

    z         = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))
    loss      = -log(sigmoid(z)) = log(1 + exp(-z))
    d_pi_win  = -beta * sigmoid(-z)
    d_pi_lose =  beta * sigmoid(-z)
"""

import math

__all__ = ["dpo_loss_and_grads"]


def dpo_loss_and_grads(
    pi_win: float,
    pi_lose: float,
    ref_win: float,
    ref_lose: float,
    beta: float,
) -> tuple[float, float, float]:
    """Return ``(loss, d_pi_win, d_pi_lose)`` for one (winner, loser) pair.

    The ``pi_*`` and ``ref_*`` inputs are log-probabilities (or log-scores) from
    the model being trained and the fixed baseline, respectively.
    """
    z = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))

    # Branch on the sign of z so exp() only sees non-positive arguments: it can
    # underflow harmlessly to 0.0 but never overflow.
    if z >= 0.0:
        e = math.exp(-z)
        loss = math.log1p(e)
        sig_neg_z = e / (1.0 + e)
    else:
        e = math.exp(z)
        loss = -z + math.log1p(e)
        sig_neg_z = 1.0 / (1.0 + e)

    grad = beta * sig_neg_z
    return loss, -grad, grad
