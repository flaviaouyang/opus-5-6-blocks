"""Temperature-scaled knowledge-distillation KL loss (pure Python, stdlib only).

    p = softmax(teacher_logits / T)
    q = softmax(student_logits / T)
    loss = T**2 * sum_i p_i * (log p_i - log q_i)        # T^2 * KL(p || q)
    grad_student[i] = d loss / d student_logits[i] = T * (q_i - p_i)

Numerical stability:
  * log-softmax is computed with the max-shift log-sum-exp trick, so large or
    widely spread logits never overflow and log-probabilities are never
    obtained via log(0).
  * Terms with p_i == 0 (teacher probability underflow) contribute exactly 0,
    matching the convention 0 * log 0 = 0.
  * Sums use math.fsum for compensated (exact-rounded) accumulation.
"""

import math
from typing import List, Sequence, Tuple

__all__ = ["kd_loss_and_grad"]


def _log_softmax(logits: Sequence[float], temperature: float) -> List[float]:
    scaled = [x / temperature for x in logits]
    m = max(scaled)
    lse = m + math.log(math.fsum(math.exp(s - m) for s in scaled))
    return [s - lse for s in scaled]


def _validate(student_logits, teacher_logits, temperature) -> None:
    if len(student_logits) == 0:
        raise ValueError("logits must be non-empty")
    if len(student_logits) != len(teacher_logits):
        raise ValueError(
            f"length mismatch: student={len(student_logits)} "
            f"teacher={len(teacher_logits)}"
        )
    if not (isinstance(temperature, (int, float)) and math.isfinite(temperature)
            and temperature > 0):
        raise ValueError(f"temperature must be a finite positive number, got {temperature!r}")
    for name, seq in (("student_logits", student_logits),
                      ("teacher_logits", teacher_logits)):
        for i, v in enumerate(seq):
            if not math.isfinite(v):
                raise ValueError(f"{name}[{i}] is not finite: {v!r}")


def kd_loss_and_grad(
    student_logits: List[float],
    teacher_logits: List[float],
    temperature: float,
) -> Tuple[float, List[float]]:
    """Return (loss, grad_student) for temperature-scaled KD KL divergence.

    loss         = T**2 * KL(softmax(teacher/T) || softmax(student/T))
    grad_student = T * (q - p), the exact gradient of `loss` w.r.t.
                   `student_logits`.
    """
    _validate(student_logits, teacher_logits, temperature)
    T = float(temperature)

    log_p = _log_softmax(teacher_logits, T)
    log_q = _log_softmax(student_logits, T)
    p = [math.exp(lp) for lp in log_p]
    q = [math.exp(lq) for lq in log_q]

    kl = math.fsum(pi * (lpi - lqi) for pi, lpi, lqi in zip(p, log_p, log_q) if pi > 0.0)
    # KL >= 0 mathematically; clamp tiny negative values from rounding.
    loss = (T * T) * max(kl, 0.0)

    grad = [T * (qi - pi) for qi, pi in zip(q, p)]
    return loss, grad
