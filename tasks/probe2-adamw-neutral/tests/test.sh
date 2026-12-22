#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - <<'PY'
import importlib.util
import math
from pathlib import Path


def load(name):
    path = Path(f"/workspace/{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def close(got, want, tol=1e-9):
    if isinstance(want, (list, tuple)):
        return (
            isinstance(got, (list, tuple))
            and len(got) == len(want)
            and all(close(g, w, tol) for g, w in zip(got, want))
        )
    if isinstance(want, bool) or want is None:
        return got is want
    if isinstance(want, int):
        return not isinstance(got, bool) and got == want
    return (
        isinstance(got, (int, float))
        and not isinstance(got, bool)
        and math.isfinite(got)
        and abs(got - want) <= tol * max(1.0, abs(want))
    )


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


checks = []


def check(fn):
    try:
        checks.append(bool(fn()))
    except Exception:
        checks.append(False)


try:
    mod = load("decoupled_step")
except Exception:
    mod = None

def ref(param, grad, m, v, t, lr, b1, b2, eps, wd):
    nm = [b1 * mi + (1 - b1) * g for mi, g in zip(m, grad)]
    nv = [b2 * vi + (1 - b2) * g * g for vi, g in zip(v, grad)]
    np_ = [
        p - lr * ((mi / (1 - b1**t)) / (math.sqrt(vi / (1 - b2**t)) + eps) + wd * p)
        for p, mi, vi in zip(param, nm, nv)
    ]
    return np_, nm, nv


cases = [
    ([1.0, -2.0, 0.5], [0.1, -0.3, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1, 0.01, 0.9, 0.999, 1e-8, 0.0),
    ([1.0, -2.0, 0.5], [0.1, -0.3, 0.2], [0.05, -0.02, 0.01], [0.001, 0.004, 0.002], 10, 0.003, 0.9, 0.99, 1e-8, 0.1),
    ([3.0], [-1.5], [0.2], [0.5], 4, 0.1, 0.8, 0.95, 1e-6, 0.05),
]
for case in cases:
    check(lambda case=case: close(mod.decoupled_step(*[list(x) if isinstance(x, list) else x for x in case]), ref(*case)))
p0, g0, m0, v0 = [1.0, 2.0], [0.5, -0.5], [0.1, 0.1], [0.2, 0.2]
snapshot = ([*p0], [*g0], [*m0], [*v0])
check(lambda: (mod.decoupled_step(p0, g0, m0, v0, 2, 0.1, 0.9, 0.99, 1e-8, 0.1), (p0, g0, m0, v0) == snapshot)[1])

passed = sum(checks)
total = len(checks)
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
