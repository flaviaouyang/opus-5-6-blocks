"""Temperature-scaled KL-divergence distillation loss with its exact gradient.

    p = softmax(teacher_logits / T),  q = softmax(student_logits / T)
    loss    = T^2 * sum_i p_i * (log p_i - log q_i)
    grad_i  = d loss / d student_logits[i] = T * (q_i - p_i)

Pure Python, standard library only.
"""

import math

__all__ = ["kd_loss_and_grad"]


def _log_softmax(logits: list[float], temperature: float) -> list[float]:
    """Return log(softmax(logits / temperature)) without overflow.

    Subtracting the maximum before dividing keeps every exponent <= 0. The
    maximum contributes exactly 1 to the partition function, so log1p over the
    remaining terms keeps full precision when one class dominates.
    """
    top = max(range(len(logits)), key=logits.__getitem__)
    peak = logits[top]
    scaled = [(z - peak) / temperature for z in logits]
    log_norm = math.log1p(
        math.fsum(math.exp(s) for i, s in enumerate(scaled) if i != top)
    )
    return [s - log_norm for s in scaled]


def _validate(name: str, logits: list[float]) -> None:
    if any(math.isnan(z) or z == math.inf for z in logits):
        raise ValueError(f"{name} must not contain NaN or +inf")
    if all(z == -math.inf for z in logits):
        raise ValueError(f"{name} must contain at least one finite value")


def kd_loss_and_grad(
    student_logits: list[float],
    teacher_logits: list[float],
    temperature: float,
) -> tuple[float, list[float]]:
    """Return ``(loss, grad_student)`` for a single logit vector pair.

    A logit of ``-inf`` denotes a masked class (probability 0). Classes with
    zero teacher probability contribute 0 to the loss; if the student assigns
    zero probability where the teacher does not, the loss is ``inf``.

    Raises:
        ValueError: on empty or mismatched inputs, NaN/+inf logits, a fully
            masked vector, or a temperature that is not finite and positive.
    """
    if len(student_logits) != len(teacher_logits):
        raise ValueError(
            "student_logits and teacher_logits must have the same length, got "
            f"{len(student_logits)} and {len(teacher_logits)}"
        )
    if not student_logits:
        raise ValueError("logits must be non-empty")
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    _validate("student_logits", student_logits)
    _validate("teacher_logits", teacher_logits)

    log_p = _log_softmax(teacher_logits, temperature)
    log_q = _log_softmax(student_logits, temperature)
    p = [math.exp(lp) for lp in log_p]
    q = [math.exp(lq) for lq in log_q]

    # Skipping p_i == 0 applies the limit 0 * log 0 = 0 and avoids 0 * inf = NaN.
    kl = math.fsum(
        pi * (lp - lq) for pi, lp, lq in zip(p, log_p, log_q) if pi > 0.0
    )
    # KL is non-negative; rounding can leave a tiny negative when p ~= q.
    loss = temperature * temperature * max(kl, 0.0)
    grad_student = [temperature * (qi - pi) for pi, qi in zip(p, q)]
    return loss, grad_student
