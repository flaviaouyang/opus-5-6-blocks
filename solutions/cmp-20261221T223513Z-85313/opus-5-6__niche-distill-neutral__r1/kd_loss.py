"""Temperature-scaled KL-divergence loss for knowledge distillation (stdlib only)."""

import math

__all__ = ["kd_loss_and_grad"]


def _log_softmax(logits: list[float], temperature: float) -> list[float]:
    """Return log(softmax(logits / temperature)) without overflow."""
    # Shifting by the max makes every exponent <= 0, with at least one equal to 0,
    # so exp() cannot overflow and the sum is always >= 1.
    top = max(logits)
    scaled = [(x - top) / temperature for x in logits]
    log_norm = math.log(math.fsum(math.exp(s) for s in scaled))
    return [s - log_norm for s in scaled]


def kd_loss_and_grad(
    student_logits: list[float],
    teacher_logits: list[float],
    temperature: float,
) -> tuple[float, list[float]]:
    """Compute T^2 * KL(p || q) and its gradient w.r.t. ``student_logits``.

    Here ``p = softmax(teacher_logits / T)`` and ``q = softmax(student_logits / T)``.
    The gradient is ``T * (q_i - p_i)``: the T^2 factor times the 1/T from the
    chain rule through ``student_logits / T``.

    Raises:
        ValueError: if the logits are empty, differ in length or are not finite,
            or if the temperature is not finite and positive.
    """
    if len(student_logits) != len(teacher_logits):
        raise ValueError(
            "student_logits and teacher_logits must have the same length, got "
            f"{len(student_logits)} and {len(teacher_logits)}"
        )
    if not student_logits:
        raise ValueError("logits must not be empty")
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if not all(map(math.isfinite, student_logits)):
        raise ValueError("student_logits must all be finite")
    if not all(map(math.isfinite, teacher_logits)):
        raise ValueError("teacher_logits must all be finite")

    log_p = _log_softmax(teacher_logits, temperature)
    log_q = _log_softmax(student_logits, temperature)
    p = [math.exp(lp) for lp in log_p]
    q = [math.exp(lq) for lq in log_q]

    # Terms whose p underflowed to 0 contribute 0 (the limit of p*log p).
    kl = math.fsum(
        pi * (lp - lq) for pi, lp, lq in zip(p, log_p, log_q) if pi > 0.0
    )
    # KL is >= 0; rounding can leave a tiny negative value when p is close to q.
    loss = temperature * temperature * max(kl, 0.0)

    grad_student = [temperature * (qi - pi) for qi, pi in zip(q, p)]
    return loss, grad_student
