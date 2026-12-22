"""Temperature-scaled KL-divergence knowledge-distillation loss (pure Python).

    p = softmax(teacher_logits / T)
    q = softmax(student_logits / T)
    loss = T^2 * sum_i p_i * (log p_i - log q_i)        # KL(p || q) * T^2
    d loss / d student_logits[i] = T * (q_i - p_i)

The T^2 factor (Hinton et al., 2015) keeps gradient magnitudes roughly
independent of temperature.
"""

import math

__all__ = ["kd_loss_and_grad"]


def _log_softmax(logits, temperature):
    """Numerically stable log-softmax of logits / temperature."""
    scaled = [x / temperature for x in logits]
    m = max(scaled)
    # Shift by the max so every exponent is <= 0 (no overflow); at least one
    # term equals exp(0) = 1, so the sum is >= 1 and the log is well defined.
    lse = m + math.log(math.fsum(math.exp(s - m) for s in scaled))
    return [s - lse for s in scaled]


def kd_loss_and_grad(student_logits, teacher_logits, temperature):
    """Return (loss, grad_student) for temperature-scaled KL distillation.

    Args:
        student_logits: list of floats, raw student logits.
        teacher_logits: list of floats, raw teacher logits (same length).
        temperature: positive finite float T.

    Returns:
        (loss, grad) where loss = T^2 * KL(p || q) and
        grad[i] = T * (q_i - p_i) is the exact gradient w.r.t. student_logits.
    """
    n = len(student_logits)
    if n == 0:
        raise ValueError("logits must be non-empty")
    if len(teacher_logits) != n:
        raise ValueError(
            f"length mismatch: student={n}, teacher={len(teacher_logits)}"
        )
    t = float(temperature)
    if not (t > 0.0 and math.isfinite(t)):
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}")
    for name, arr in (("student_logits", student_logits), ("teacher_logits", teacher_logits)):
        for x in arr:
            if not math.isfinite(x):
                raise ValueError(f"{name} contains non-finite value {x!r}")

    log_p = _log_softmax(teacher_logits, t)
    log_q = _log_softmax(student_logits, t)
    p = [math.exp(lp) for lp in log_p]
    q = [math.exp(lq) for lq in log_q]

    # Use log-probabilities directly (never log(p)), so terms where p_i
    # underflows to 0 contribute exactly 0 (lim p->0 of p*log p = 0).
    kl = math.fsum(pi * (lpi - lqi) for pi, lpi, lqi in zip(p, log_p, log_q))
    # KL is non-negative mathematically; clamp tiny negative rounding error.
    if kl < 0.0:
        kl = 0.0
    loss = (t * t) * kl

    grad = [t * (qi - pi) for qi, pi in zip(q, p)]
    return loss, grad
