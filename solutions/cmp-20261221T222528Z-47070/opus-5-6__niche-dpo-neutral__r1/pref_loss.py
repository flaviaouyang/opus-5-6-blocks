"""Numerically stable pairwise log-ratio preference loss with exact gradients.

With ``z = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))``:

    loss      = -log(sigmoid(z)) = log(1 + exp(-z))
    d_pi_win  = -beta * sigmoid(-z)
    d_pi_lose =  beta * sigmoid(-z)

All score inputs are log-probabilities (or any log-scale scores).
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
    """Return ``(loss, d_loss/d_pi_win, d_loss/d_pi_lose)`` for one pair."""
    z = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))

    # Branch on the sign of z so exp() only ever sees a non-positive argument:
    # it can underflow harmlessly to 0.0 but never overflow.
    if z >= 0.0:
        e = math.exp(-z)
        loss = math.log1p(e)
        sig_neg = e / (1.0 + e)  # sigmoid(-z), keeps tiny values accurate
    else:
        e = math.exp(z)
        loss = -z + math.log1p(e)
        sig_neg = 1.0 / (1.0 + e)

    grad = beta * sig_neg
    return loss, -grad, grad
