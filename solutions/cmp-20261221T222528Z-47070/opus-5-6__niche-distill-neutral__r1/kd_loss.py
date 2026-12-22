"""Numerically stable temperature-scaled knowledge-distillation loss.

Pure Python, standard library ``math`` only.
"""

import math

__all__ = ["kd_loss_and_grad"]


def _log_softmax(logits: list[float], temperature: float) -> list[float]:
    """Return log(softmax(logits / temperature))."""
    top = max(range(len(logits)), key=logits.__getitem__)
    # Shift before dividing, so every scaled value is <= 0 and exp() can't overflow.
    scaled = [(z - logits[top]) / temperature for z in logits]
    # The top entry contributes exactly 1; log1p keeps precision when the rest is tiny.
    log_norm = math.log1p(
        math.fsum(math.exp(s) for i, s in enumerate(scaled) if i != top)
    )
    return [s - log_norm for s in scaled]


def _kl_term(p: float, q: float, log_p: float, log_q: float) -> float:
    """Return p * (log_p - log_q) + (q - p), which is always >= 0.

    The extra (q - p) sums to zero over a distribution, so the total is still
    KL(p || q). Without it, near-equal p and q give large terms of opposite sign
    whose rounding error is then magnified by T**2.
    """
    if p == 0.0:  # limit of p * log(p) is 0; also avoids 0 * inf
        return q
    d = log_q - log_p
    if abs(d) < 1.0:
        return p * (math.expm1(d) - d)
    return (q - p) - p * d


def kd_loss_and_grad(
    student_logits: list[float],
    teacher_logits: list[float],
    temperature: float,
) -> tuple[float, list[float]]:
    """Temperature-scaled KL distillation loss and its gradient.

    With p = softmax(teacher_logits / T) and q = softmax(student_logits / T):

        loss            = T**2 * sum(p_i * (log p_i - log q_i))
        grad_student[i] = d loss / d student_logits[i] = T * (q_i - p_i)

    The teacher is treated as a constant.

    Raises:
        ValueError: if the logits are empty, differ in length or contain
            non-finite values, or if temperature is not finite and positive.
    """
    if len(student_logits) != len(teacher_logits):
        raise ValueError(
            "student_logits and teacher_logits must have the same length, got "
            f"{len(student_logits)} and {len(teacher_logits)}"
        )
    if not student_logits:
        raise ValueError("logits must not be empty")
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if not all(map(math.isfinite, student_logits)):
        raise ValueError("student_logits must be finite")
    if not all(map(math.isfinite, teacher_logits)):
        raise ValueError("teacher_logits must be finite")

    log_p = _log_softmax(teacher_logits, temperature)
    log_q = _log_softmax(student_logits, temperature)
    p = [math.exp(v) for v in log_p]
    q = [math.exp(v) for v in log_q]

    kl = math.fsum(map(_kl_term, p, q, log_p, log_q))
    loss = temperature * (temperature * kl)
    grad_student = [temperature * (qi - pi) for pi, qi in zip(p, q)]
    return loss, grad_student
