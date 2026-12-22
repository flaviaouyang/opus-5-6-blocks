"""Discounted returns and generalized advantage estimation (GAE).

Both functions treat the input as a single trajectory segment: there is no
handling of episode boundaries inside the sequence.
"""

from collections.abc import Sequence

__all__ = ["discounted_returns", "smoothed_advantages"]


def _discounted_suffix_sums(xs: Sequence[float], discount: float) -> list[float]:
    """Return ``S`` with ``S[t] = xs[t] + discount * S[t+1]`` and ``S[T] = 0``."""
    out = [0.0] * len(xs)
    acc = 0.0
    for t in range(len(xs) - 1, -1, -1):
        acc = xs[t] + discount * acc
        out[t] = acc
    return out


def discounted_returns(rewards: Sequence[float], gamma: float) -> list[float]:
    """Return ``G`` with ``G[t] = rewards[t] + gamma * G[t+1]`` and ``G[T] = 0``."""
    return _discounted_suffix_sums(rewards, gamma)


def smoothed_advantages(
    rewards: Sequence[float],
    values: Sequence[float],
    gamma: float,
    lam: float,
) -> list[float]:
    """Return GAE(lambda) advantages for one trajectory segment.

    ``values`` has one more entry than ``rewards``; the last is the bootstrap
    value of the state after the final reward (0 if that state is terminal).

        delta[t] = rewards[t] + gamma * values[t+1] - values[t]
        A[t]     = delta[t] + gamma * lam * A[t+1],  A[T] = 0

    Raises:
        ValueError: if ``len(values) != len(rewards) + 1``.
    """
    if len(values) != len(rewards) + 1:
        raise ValueError(
            f"values must have length len(rewards) + 1 = {len(rewards) + 1}, "
            f"got {len(values)}"
        )
    deltas = [
        r + gamma * values[t + 1] - values[t] for t, r in enumerate(rewards)
    ]
    return _discounted_suffix_sums(deltas, gamma * lam)
