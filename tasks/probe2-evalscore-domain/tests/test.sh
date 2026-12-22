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
    mod = load("seq_scores")
except Exception:
    mod = None

check(lambda: close(mod.exact_match([1, 2, 3], [1, 2, 3]), 1.0) and close(mod.exact_match([1, 2], [2, 1]), 0.0))
check(lambda: close(mod.token_f1([1, 1, 2], [1, 2, 2]), 2 / 3))
check(lambda: close(mod.token_f1([1, 1, 1], [1]), 0.5))
check(lambda: close(mod.token_f1([], []), 1.0))
check(lambda: close(mod.token_f1([], [1]), 0.0) and close(mod.token_f1([4], [5]), 0.0))
check(lambda: (lambda out: close(out["em"], 0.5) and close(out["f1"], 0.75))(mod.aggregate([([1, 2], [1, 2]), ([1, 1, 1], [1])])))
check(lambda: (lambda out: close(out["em"], 0.0) and close(out["f1"], 0.0))(mod.aggregate([])))

passed = sum(checks)
total = len(checks)
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
