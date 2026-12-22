"""Discounted returns and generalized advantage estimation (GAE).

Both functions treat the input as a single trajectory segment with no internal
episode boundaries, and run in O(T) with one backward pass.
"""

from collections.abc import Sequence

__all__ = ["discounted_returns", "smoothed_advantages"]


def discounted_returns(rewards: Sequence[float], gamma: float) -> list[float]:
    """Return ``G`` with ``G[t] = rewards[t] + gamma * G[t+1]`` and ``G[T] = 0``."""
    returns = [0.0] * len(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def smoothed_advantages(
    rewards: Sequence[float],
    values: Sequence[float],
    gamma: float,
    lam: float,
) -> list[float]:
    """Return the GAE(gamma, lam) advantages ``A``.

    ``delta[t] = rewards[t] + gamma * values[t+1] - values[t]`` and
    ``A[t] = delta[t] + gamma * lam * A[t+1]`` with ``A[T] = 0``.

    ``values`` has one more entry than ``rewards``: the last is the bootstrap
    value of the state after the final reward (0 if that state is terminal).

    Raises:
        ValueError: if ``len(values) != len(rewards) + 1``.
    """
    if len(values) != len(rewards) + 1:
        raise ValueError(
            f"values must have length len(rewards) + 1 = {len(rewards) + 1}, "
            f"got {len(values)}"
        )

    advantages = [0.0] * len(rewards)
    decay = gamma * lam
    running = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        running = delta + decay * running
        advantages[t] = running
    return advantages
