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
    mod = load("warm_cosine")
except Exception:
    mod = None

check(lambda: close(mod.schedule(0, 100, 1000, 2.0, 0.2), 0.0))
check(lambda: close(mod.schedule(25, 100, 1000, 2.0, 0.2), 0.5))
check(lambda: close(mod.schedule(100, 100, 1000, 2.0, 0.2), 2.0))
check(lambda: close(mod.schedule(550, 100, 1000, 2.0, 0.2), 1.1))
check(lambda: close(mod.schedule(325, 100, 1000, 2.0, 0.2), 0.2 + 1.8 * 0.5 * (1 + math.cos(math.pi * 0.25))))
check(lambda: close(mod.schedule(1000, 100, 1000, 2.0, 0.2), 0.2))
check(lambda: close(mod.schedule(5000, 100, 1000, 2.0, 0.2), 0.2))
check(lambda: close(mod.schedule(0, 0, 10, 3.0, 1.0), 3.0))

passed = sum(checks)
total = len(checks)
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
