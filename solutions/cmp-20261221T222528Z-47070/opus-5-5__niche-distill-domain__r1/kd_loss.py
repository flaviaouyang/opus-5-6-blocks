"""Temperature-scaled knowledge-distillation KL loss (pure Python, stdlib only).

    p = softmax(teacher_logits / T)
    q = softmax(student_logits / T)
    loss = T**2 * sum_i p_i * (log p_i - log q_i)        # T^2 * KL(p || q)
    grad_student[i] = d loss / d student_logits[i] = T * (q_i - p_i)
"""

import math

__all__ = ["kd_loss_and_grad"]


def _log_softmax(scaled):
    """Numerically stable log-softmax via the log-sum-exp trick."""
    m = max(scaled)
    lse = m + math.log(math.fsum(math.exp(x - m) for x in scaled))
    return [x - lse for x in scaled]


def kd_loss_and_grad(student_logits, teacher_logits, temperature):
    """Return (loss, grad_student) for temperature-scaled KL distillation."""
    n = len(student_logits)
    if n == 0:
        raise ValueError("logits must be non-empty")
    if len(teacher_logits) != n:
        raise ValueError(
            f"length mismatch: student={n}, teacher={len(teacher_logits)}"
        )
    T = float(temperature)
    if not (math.isfinite(T) and T > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")

    s_scaled = [float(x) / T for x in student_logits]
    t_scaled = [float(x) / T for x in teacher_logits]
    if not all(math.isfinite(x) for x in s_scaled + t_scaled):
        raise ValueError("logits (divided by temperature) must be finite")

    log_q = _log_softmax(s_scaled)
    log_p = _log_softmax(t_scaled)

    q = [math.exp(v) for v in log_q]
    p = [math.exp(v) for v in log_p]

    # Terms with p_i == 0 (incl. underflow) contribute 0 by the 0*log0 = 0 convention.
    kl = math.fsum(pi * (lpi - lqi) for pi, lpi, lqi in zip(p, log_p, log_q) if pi > 0.0)
    kl = max(kl, 0.0)  # clamp tiny negative rounding error; KL >= 0
    loss = T * T * kl

    grad = [T * (qi - pi) for qi, pi in zip(q, p)]
    return loss, grad
