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
    mod = load("tiled_matmul")
except Exception:
    mod = None

def gen(rows, cols, seed):
    return [[((i * 7 + j * 3 + seed) % 11 - 5) / 4 for j in range(cols)] for i in range(rows)]


def naive(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]


a1, b1 = gen(3, 4, 0), gen(4, 2, 5)
a2, b2 = gen(5, 5, 2), gen(5, 5, 9)
for tile in (1, 2, 3, 5):
    check(lambda tile=tile: close(mod.tiled_matmul(a1, b1, tile), naive(a1, b1)))
check(lambda: close(mod.tiled_matmul(a2, b2, 2), naive(a2, b2)))
check(lambda: close(mod.tiled_matmul(a2, b2, 4), naive(a2, b2)))
check(lambda: raises(lambda: mod.tiled_matmul(a1, a1, 2)))
check(lambda: raises(lambda: mod.tiled_matmul(a1, b1, 0)))

passed = sum(checks)
total = len(checks)
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
