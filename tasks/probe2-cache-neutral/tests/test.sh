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
    mod = load("prefix_cache")
except Exception:
    mod = None

def basic():
    cache = mod.PrefixCache(4)
    cache.put([1, 2], "a")
    cache.put([1, 2, 3], "b")
    cache.put([7], "c")
    return (
        cache.get_longest([1, 2, 3, 4]) == (3, "b")
        and cache.get_longest([1, 2, 9]) == (2, "a")
        and cache.get_longest([2, 1]) == (0, None)
    )


def lru():
    cache = mod.PrefixCache(2)
    cache.put([1], "a")
    cache.put([2], "b")
    cache.get_longest([1, 5])
    cache.put([3], "c")
    return cache.get_longest([2]) == (0, None) and cache.get_longest([1]) == (1, "a") and cache.get_longest([3]) == (1, "c")


def update():
    cache = mod.PrefixCache(2)
    cache.put([1], "a")
    cache.put([2], "b")
    cache.put([1], "z")
    cache.put([3], "c")
    return cache.get_longest([1]) == (1, "z") and cache.get_longest([2]) == (0, None)


check(basic)
check(lru)
check(update)
check(lambda: raises(lambda: mod.PrefixCache(2).put([], "x")))

passed = sum(checks)
total = len(checks)
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
