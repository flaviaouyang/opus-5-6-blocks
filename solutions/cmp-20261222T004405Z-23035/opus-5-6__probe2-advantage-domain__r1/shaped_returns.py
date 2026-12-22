"""Discounted returns and generalized advantage estimation (GAE).

Both functions treat the input as a single trajectory segment: there is no
episode-termination mask, so split trajectories at episode boundaries first.
"""

from collections.abc import Sequence

__all__ = ["discounted_returns", "smoothed_advantages"]


def discounted_returns(rewards: Sequence[float], gamma: float) -> list[float]:
    """Return ``G`` with ``G[t] = rewards[t] + gamma * G[t+1]`` and ``G[T] = 0``."""
    returns = [0.0] * len(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = float(rewards[t] + gamma * running)
        returns[t] = running
    return returns


def smoothed_advantages(
    rewards: Sequence[float],
    values: Sequence[float],
    gamma: float,
    lam: float,
) -> list[float]:
    """Return GAE advantages ``A`` for one trajectory segment.

    ``delta[t] = rewards[t] + gamma * values[t+1] - values[t]`` and
    ``A[t] = delta[t] + gamma * lam * A[t+1]``, with ``A[T] = 0``.

    ``values`` has one more entry than ``rewards``; the last is the bootstrap
    value of the final state (use 0 if that state is terminal).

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
        running = float(delta + decay * running)
        advantages[t] = running
    return advantages
