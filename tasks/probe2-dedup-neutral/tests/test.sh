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
    mod = load("near_dup")
except Exception:
    mod = None

a, b, c = [1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7]
check(lambda: mod.dedup([a, list(a), [9, 8, 7, 6]], 2, 0.9) == [0, 2])
check(lambda: mod.dedup([a, b, c], 2, 0.5) == [0, 2])
check(lambda: mod.dedup([a, b, c], 2, 0.7) == [0, 1, 2])
check(lambda: mod.dedup([a, b], 2, 0.6) == [0])
check(lambda: mod.dedup([[4], [4], [5]], 3, 0.5) == [0, 2])
check(lambda: mod.dedup([], 2, 0.5) == [])

passed = sum(checks)
total = len(checks)
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
