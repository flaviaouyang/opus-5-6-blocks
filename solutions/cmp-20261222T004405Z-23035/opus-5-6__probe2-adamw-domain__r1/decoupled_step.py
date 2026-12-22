"""Decoupled-weight-decay Adam (AdamW) update step, pure Python."""

import math


def decoupled_step(param, grad, m, v, t, lr, beta1, beta2, eps, weight_decay):
    """Perform one AdamW update step.

    Returns (new_param, new_m, new_v) as new lists; inputs are not mutated.
    The weight-decay term uses the old ``param`` and is applied directly to
    the parameter (decoupled), not folded into the gradient.
    """
    n = len(param)
    if not (len(grad) == len(m) == len(v) == n):
        raise ValueError("param, grad, m and v must have equal length")
    if t < 1:
        raise ValueError("t must be >= 1")

    bc1 = 1.0 - beta1 ** t
    bc2 = 1.0 - beta2 ** t

    new_param = []
    new_m = []
    new_v = []
    for p, g, mi, vi in zip(param, grad, m, v):
        nm = beta1 * mi + (1.0 - beta1) * g
        nv = beta2 * vi + (1.0 - beta2) * g * g
        m_hat = nm / bc1
        v_hat = nv / bc2
        np_ = p - lr * (m_hat / (math.sqrt(v_hat) + eps) + weight_decay * p)
        new_param.append(np_)
        new_m.append(nm)
        new_v.append(nv)

    return new_param, new_m, new_v
