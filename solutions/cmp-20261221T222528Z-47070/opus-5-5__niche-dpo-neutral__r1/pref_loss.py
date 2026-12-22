"""Numerically stable pairwise log-ratio preference loss (DPO-style).

    z      = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))
    loss   = -log(sigmoid(z)) = log(1 + exp(-z)) = softplus(-z)
    d_win  = -beta * sigmoid(-z)
    d_lose = +beta * sigmoid(-z)

All quantities are computed without overflow for arbitrarily large |z|.
Pure Python: stdlib ``math`` only.
"""

import math

__all__ = ["dpo_loss_and_grads", "softplus", "sigmoid"]


def softplus(x: float) -> float:
    """Stable log(1 + exp(x))."""
    if x > 0.0:
        # x + log(1 + exp(-x)); exp(-x) in (0, 1], no overflow.
        return x + math.log1p(math.exp(-x))
    # exp(x) in (0, 1], no overflow; log1p keeps precision for tiny exp(x).
    return math.log1p(math.exp(x))


def sigmoid(x: float) -> float:
    """Stable 1 / (1 + exp(-x))."""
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

    Args are log-probabilities (or scores) of the winning/losing item under the
    policy (``pi_*``) and the reference/baseline ranker (``ref_*``), plus the
    temperature ``beta``.
    """
    # Group as log-ratios first: this is the intended formula and reduces
    # cancellation when pi and ref are large but close.
    margin = (pi_win - ref_win) - (pi_lose - ref_lose)
    z = beta * margin

    if math.isnan(z):
        nan = float("nan")
        return nan, nan, nan

    loss = softplus(-z)
    s = sigmoid(-z)  # = 1 - sigmoid(z), computed directly to avoid cancellation
    d_pi_win = -beta * s
    d_pi_lose = beta * s
    return loss, d_pi_win, d_pi_lose
