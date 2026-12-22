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
    mod = load("avg_sync")
except Exception:
    mod = None

check(lambda: close(mod.aggregate([[1.0, 2.0], [3.0, 4.0]], [1.0, 1.0], 100.0), [2.0, 3.0]))
check(lambda: close(mod.aggregate([[1.0, 2.0], [3.0, 4.0]], [1.0, 3.0], 100.0), [2.5, 3.5]))
check(lambda: close(mod.aggregate([[3.0, 4.0], [3.0, 4.0]], [2.0, 2.0], 1.0), [0.6, 0.8]))
check(lambda: close(mod.aggregate([[0.3, 0.4]], [5.0], 0.5), [0.3, 0.4]))
check(lambda: raises(lambda: mod.aggregate([[1.0], [2.0]], [0.0, 0.0], 1.0)))
check(lambda: raises(lambda: mod.aggregate([[1.0, 2.0], [3.0]], [1.0, 1.0], 1.0)))
check(lambda: raises(lambda: mod.aggregate([], [], 1.0)))

passed = sum(checks)
total = len(checks)
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
