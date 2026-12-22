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
    mod = load("affine_quant")
except Exception:
    mod = None

def ref_q(values, bits):
    lo, hi = min(min(values), 0.0), max(max(values), 0.0)
    qmax = 2**bits - 1
    scale = (hi - lo) / qmax if hi != lo else 1.0
    rnd = lambda x: math.floor(x + 0.5)
    zp = max(0, min(qmax, rnd(-lo / scale)))
    return [max(0, min(qmax, rnd(v / scale) + zp)) for v in values], scale, zp


mixed = [-1.0, -0.25, 0.0, 0.4, 2.0]
halves = [0.0, 0.5, 1.5, 2.5, 255.0]
check(lambda: close(mod.quantize(mixed, 8), ref_q(mixed, 8)))
check(lambda: close(mod.quantize(mixed, 4), ref_q(mixed, 4)))
check(lambda: close(mod.quantize(halves, 8), ([0, 1, 2, 3, 255], 1.0, 0)))
check(lambda: close(mod.quantize([0.0, 0.0], 8), ([0, 0], 1.0, 0)))
check(lambda: all(isinstance(x, int) and not isinstance(x, bool) for x in mod.quantize(mixed, 8)[0]))
check(lambda: close(mod.dequantize([0, 3, 10], 0.5, 3), [-1.5, 0.0, 3.5]))
check(lambda: raises(lambda: mod.quantize([], 8)))

passed = sum(checks)
total = len(checks)
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
