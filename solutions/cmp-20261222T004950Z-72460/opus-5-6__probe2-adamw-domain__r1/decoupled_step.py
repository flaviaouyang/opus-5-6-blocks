"""Decoupled weight-decay Adam (AdamW-style) update step in pure Python."""

import math


def decoupled_step(param, grad, m, v, t, lr, beta1, beta2, eps, weight_decay):
    """Perform one decoupled weight-decay Adam step.

    Args:
        param, grad, m, v: equal-length lists of floats (not mutated).
        t: 1-based step count (t >= 1).
        lr, beta1, beta2, eps, weight_decay: hyperparameters.

    Returns:
        (new_param, new_m, new_v) as new lists of floats.
    """
    n = len(param)
    if not (len(grad) == len(m) == len(v) == n):
        raise ValueError("param, grad, m and v must have equal length")
    if t < 1:
        raise ValueError("t must be >= 1")

    bias_correction1 = 1.0 - beta1 ** t
    bias_correction2 = 1.0 - beta2 ** t

    new_param = []
    new_m = []
    new_v = []
    for p, g, m_i, v_i in zip(param, grad, m, v):
        m_new = beta1 * m_i + (1.0 - beta1) * g
        v_new = beta2 * v_i + (1.0 - beta2) * g * g
        m_hat = m_new / bias_correction1
        v_hat = v_new / bias_correction2
        p_new = p - lr * (m_hat / (math.sqrt(v_hat) + eps) + weight_decay * p)
        new_param.append(p_new)
        new_m.append(m_new)
        new_v.append(v_new)

    return new_param, new_m, new_v
