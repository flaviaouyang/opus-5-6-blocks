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
    mod = load("shaped_returns")
except Exception:
    mod = None

r, v = [1.0, 0.0, 2.0, -1.0], [0.5, 0.2, 0.8, 0.1, 0.3]


def ref_adv(rewards, values, gamma, lam):
    out, acc = [0.0] * len(rewards), 0.0
    for t in reversed(range(len(rewards))):
        acc = rewards[t] + gamma * values[t + 1] - values[t] + gamma * lam * acc
        out[t] = acc
    return out


check(lambda: close(mod.discounted_returns([1.0, 2.0, 3.0], 0.5), [2.75, 3.5, 3.0]))
check(lambda: close(mod.discounted_returns(r, 0.0), r))
check(lambda: close(mod.smoothed_advantages(r, v, 0.9, 0.95), ref_adv(r, v, 0.9, 0.95)))
check(lambda: close(mod.smoothed_advantages(r, v, 0.9, 0.0), ref_adv(r, v, 0.9, 0.0)))
check(lambda: close(mod.smoothed_advantages(r, v, 1.0, 1.0), ref_adv(r, v, 1.0, 1.0)))
check(lambda: raises(lambda: mod.smoothed_advantages(r, v[:-1], 0.9, 0.9)))
check(lambda: mod.discounted_returns([], 0.9) == [] and mod.smoothed_advantages([], [0.0], 0.9, 0.9) == [])

passed = sum(checks)
total = len(checks)
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
