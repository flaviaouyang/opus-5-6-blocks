"""Temperature-scaled knowledge-distillation KL loss with exact gradient.

Pure Python (stdlib + math only).

    p = softmax(teacher_logits / T)
    q = softmax(student_logits / T)
    loss = T**2 * sum_i p_i * (log p_i - log q_i)        # T^2 * KL(p || q)
    grad_student[i] = d loss / d student_logits[i] = T * (q_i - p_i)

Numerical stability: log-probabilities are computed with the log-sum-exp
trick (max-shifted), so no exp() ever overflows and log() is never applied
to an underflowed probability. Sums use math.fsum for accurate accumulation.
"""

import math

__all__ = ["kd_loss_and_grad"]


def _log_softmax(logits: list[float], temperature: float) -> list[float]:
    scaled = [z / temperature for z in logits]
    m = max(scaled)
    lse = m + math.log(math.fsum(math.exp(s - m) for s in scaled))
    return [s - lse for s in scaled]


def _validate(name: str, values: list[float]) -> None:
    for v in values:
        if not math.isfinite(v):
            raise ValueError(f"{name} must contain only finite values, got {v!r}")


def kd_loss_and_grad(
    student_logits: list[float],
    teacher_logits: list[float],
    temperature: float,
) -> tuple[float, list[float]]:
    """Return (loss, grad_student) for temperature-scaled KL distillation.

    loss = T^2 * KL(softmax(teacher/T) || softmax(student/T))
    grad_student[i] = T * (q_i - p_i)
    """
    n = len(student_logits)
    if n == 0:
        raise ValueError("logits must be non-empty")
    if len(teacher_logits) != n:
        raise ValueError(
            f"length mismatch: student={n}, teacher={len(teacher_logits)}"
        )
    if not (isinstance(temperature, (int, float)) and math.isfinite(temperature)
            and temperature > 0):
        raise ValueError(f"temperature must be a finite positive number, got {temperature!r}")
    _validate("student_logits", student_logits)
    _validate("teacher_logits", teacher_logits)

    T = float(temperature)
    log_p = _log_softmax(teacher_logits, T)
    log_q = _log_softmax(student_logits, T)
    p = [math.exp(lp) for lp in log_p]
    q = [math.exp(lq) for lq in log_q]

    # log_p and log_q are always finite, so p_i == 0 (underflow) contributes 0.
    kl = math.fsum(pi * (lpi - lqi) for pi, lpi, lqi in zip(p, log_p, log_q))
    kl = max(kl, 0.0)  # KL >= 0; clamp tiny negative rounding error
    loss = T * T * kl

    grad = [T * (qi - pi) for qi, pi in zip(q, p)]
    return loss, grad
