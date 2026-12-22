"""Adam-style adaptive step with decoupled weight decay (AdamW), pure Python."""

import math


def decoupled_step(
    param: list[float],
    grad: list[float],
    m: list[float],
    v: list[float],
    t: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> tuple[list[float], list[float], list[float]]:
    """Apply one update and return ``(new_param, new_m, new_v)`` as new lists.

    ``t`` is the 1-based step count. The decay term is computed from the old
    ``param`` and scaled by ``lr``; it never enters the moment estimates.

    Raises ValueError if the lists differ in length or ``t < 1``.
    """
    if not len(param) == len(grad) == len(m) == len(v):
        raise ValueError("param, grad, m and v must have equal lengths")
    if t < 1:
        raise ValueError("t must be >= 1")

    bias1 = 1 - beta1**t
    bias2 = 1 - beta2**t

    new_param: list[float] = []
    new_m: list[float] = []
    new_v: list[float] = []
    for p, g, m_i, v_i in zip(param, grad, m, v):
        m_next = beta1 * m_i + (1 - beta1) * g
        v_next = beta2 * v_i + (1 - beta2) * g**2
        m_hat = m_next / bias1
        v_hat = v_next / bias2
        new_param.append(p - lr * (m_hat / (math.sqrt(v_hat) + eps) + weight_decay * p))
        new_m.append(m_next)
        new_v.append(v_next)
    return new_param, new_m, new_v
