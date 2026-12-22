"""Temperature-scaled KL-divergence distillation loss (stdlib only).

With p = softmax(teacher / T) and q = softmax(student / T):

    loss    = T^2 * sum_i p_i * (log p_i - log q_i)
    grad[i] = d loss / d student[i] = T * (q_i - p_i)

The T^2 factor keeps gradient magnitudes comparable across temperatures
(Hinton et al., 2015); one factor of T cancels against d(student / T).
"""

import math

__all__ = ["kd_loss_and_grad"]


def _log_softmax(logits: list[float], temperature: float, name: str) -> list[float]:
    """Return log(softmax(logits / temperature)); -inf entries mean "masked"."""
    if any(math.isnan(x) or x == math.inf for x in logits):
        raise ValueError(f"{name} must not contain NaN or +inf")
    k = max(range(len(logits)), key=logits.__getitem__)
    top = logits[k]
    if top == -math.inf:
        raise ValueError(f"{name} must contain at least one finite value")

    # Shifting by the max makes every exponent <= 0, so exp() cannot overflow.
    # The max term is exactly 1, so log1p over the remaining terms retains
    # precision when the distribution is nearly one-hot.
    z = [(x - top) / temperature for x in logits]
    log_norm = math.log1p(math.fsum(math.exp(v) for i, v in enumerate(z) if i != k))
    return [v - log_norm for v in z]


def kd_loss_and_grad(
    student_logits: list[float],
    teacher_logits: list[float],
    temperature: float,
) -> tuple[float, list[float]]:
    """Return ``(loss, grad_student)`` for a single position.

    Logits of -inf are treated as masked classes. Where the teacher
    probability is zero the KL term is zero; if the student masks a class with
    nonzero teacher probability, the loss is +inf.

    Raises:
        ValueError: on empty or mismatched inputs, NaN/+inf logits, logits that
            are all -inf, or a temperature that is not positive and finite.
    """
    if len(student_logits) != len(teacher_logits):
        raise ValueError(
            f"length mismatch: {len(student_logits)} student logits vs "
            f"{len(teacher_logits)} teacher logits"
        )
    if not student_logits:
        raise ValueError("logits must be non-empty")
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError("temperature must be positive and finite")

    log_q = _log_softmax(student_logits, temperature, "student_logits")
    log_p = _log_softmax(teacher_logits, temperature, "teacher_logits")
    p = [math.exp(v) for v in log_p]
    q = [math.exp(v) for v in log_q]

    # Skipping p_i == 0 applies the limit x*log(x) -> 0 and avoids 0 * inf = NaN.
    kl = math.fsum(
        pi * (lp - lq) for pi, lp, lq in zip(p, log_p, log_q) if pi > 0.0
    )
    # KL >= 0 mathematically; rounding can leave a tiny negative when p ~= q.
    loss = temperature * temperature * max(kl, 0.0)
    grad = [temperature * (qi - pi) for pi, qi in zip(p, q)]
    return loss, grad
