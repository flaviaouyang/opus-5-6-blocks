"""Discounted returns and lambda-smoothed advantages for a single trajectory."""

from collections.abc import Sequence

__all__ = ["discounted_returns", "smoothed_advantages"]


def discounted_returns(rewards: Sequence[float], gamma: float) -> list[float]:
    """Return ``G`` where ``G[t] = rewards[t] + gamma * G[t+1]`` and ``G[T] = 0``."""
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
    """Return ``A`` where ``A[t] = delta[t] + gamma * lam * A[t+1]`` and ``A[T] = 0``.

    ``delta[t] = rewards[t] + gamma * values[t+1] - values[t]``. ``values`` holds
    one more entry than ``rewards``: the last is the bootstrap value of the final
    state (use 0 if that state is terminal).

    Raises:
        ValueError: if ``len(values) != len(rewards) + 1``.
    """
    if len(values) != len(rewards) + 1:
        raise ValueError(
            f"values must have length len(rewards) + 1 = {len(rewards) + 1}, "
            f"got {len(values)}"
        )
    advantages = [0.0] * len(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        running = delta + gamma * lam * running
        advantages[t] = running
    return advantages
