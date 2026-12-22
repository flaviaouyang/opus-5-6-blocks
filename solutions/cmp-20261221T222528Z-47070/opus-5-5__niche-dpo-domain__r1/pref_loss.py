"""Numerically stable pairwise DPO preference loss and its exact gradients.

    z         = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))
    loss      = -log(sigmoid(z)) = log(1 + exp(-z)) = softplus(-z)
    d_pi_win  = -beta * sigmoid(-z)
    d_pi_lose =  beta * sigmoid(-z)

Pure Python (stdlib ``math`` only). No ``exp`` call ever receives a positive
argument, so nothing overflows for any finite or infinite ``z``.
"""

import math

__all__ = ["dpo_loss_and_grads"]


def _softplus_neg(z: float) -> float:
    """Return log(1 + exp(-z)) without overflow or loss of precision."""
    # softplus(x) = max(x, 0) + log1p(exp(-|x|)), with x = -z.
    return max(-z, 0.0) + math.log1p(math.exp(-abs(z)))


def _sigmoid_neg(z: float) -> float:
    """Return sigmoid(-z) = 1 / (1 + exp(z)) without overflow."""
    if z >= 0.0:
        e = math.exp(-z)          # in (0, 1]; underflows gracefully to 0
        return e / (1.0 + e)
    return 1.0 / (1.0 + math.exp(z))  # exp(z) in (0, 1)


def dpo_loss_and_grads(
    pi_win: float,
    pi_lose: float,
    ref_win: float,
    ref_lose: float,
    beta: float,
) -> tuple[float, float, float]:
    """Compute the DPO loss and its gradients w.r.t. ``(pi_win, pi_lose)``.

    Args:
        pi_win:   policy log-prob of the preferred completion.
        pi_lose:  policy log-prob of the dispreferred completion.
        ref_win:  frozen reference log-prob of the preferred completion.
        ref_lose: frozen reference log-prob of the dispreferred completion.
        beta:     KL-strength temperature.

    Returns:
        ``(loss, d_pi_win, d_pi_lose)``.

    Raises:
        ValueError: if any input is NaN, or the margin ``z`` is undefined
            (e.g. ``inf - inf`` or ``0 * inf``).
    """
    args = (pi_win, pi_lose, ref_win, ref_lose, beta)
    if any(math.isnan(a) for a in args):
        raise ValueError("dpo_loss_and_grads: NaN input")

    z = beta * ((pi_win - ref_win) - (pi_lose - ref_lose))
    if math.isnan(z):
        raise ValueError("dpo_loss_and_grads: margin z is undefined (NaN)")

    loss = _softplus_neg(z)
    s = _sigmoid_neg(z)
    d_pi_win = -beta * s
    d_pi_lose = beta * s
    # Normalize -0.0 to 0.0 for cleanliness when the gradient vanishes.
    return loss, d_pi_win + 0.0, d_pi_lose + 0.0
