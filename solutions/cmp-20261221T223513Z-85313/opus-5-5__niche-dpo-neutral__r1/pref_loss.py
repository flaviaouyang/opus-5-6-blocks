"""Numerically stable pairwise log-ratio preference loss (DPO-style).

    z      = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))
    loss   = -log(sigmoid(z)) = log(1 + exp(-z)) = softplus(-z)
    d_pi_win  = -beta * sigmoid(-z)
    d_pi_lose =  beta * sigmoid(-z)

Pure Python (stdlib ``math`` only). Stable for arbitrarily large |z|.
"""

import math

__all__ = ["dpo_loss_and_grads"]


def _softplus(x: float) -> float:
    """log(1 + exp(x)) without overflow or precision loss."""
    if x > 0.0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def _sigmoid(x: float) -> float:
    """1 / (1 + exp(-x)) without overflow."""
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
    """Return ``(loss, d_pi_win, d_pi_lose)``.

    Inputs are log-probabilities (or scores) of the policy and reference
    ranker for the preferred (win) and dispreferred (lose) items.
    """
    args = (pi_win, pi_lose, ref_win, ref_lose, beta)
    if any(math.isnan(a) for a in args):
        nan = float("nan")
        return nan, nan, nan

    # Compute the two log-ratios first to limit cancellation error.
    z = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))
    if math.isnan(z):  # e.g. inf - inf, or 0 * inf
        nan = float("nan")
        return nan, nan, nan

    loss = _softplus(-z)
    s = _sigmoid(-z)
    d_pi_win = -beta * s
    d_pi_lose = beta * s
    # Avoid returning -0.0 when the gradient underflows / beta is 0.
    return loss, d_pi_win + 0.0, d_pi_lose + 0.0
