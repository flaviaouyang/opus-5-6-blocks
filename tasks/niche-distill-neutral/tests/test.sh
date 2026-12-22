#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - <<'PY'
import importlib.util
import math
from pathlib import Path

def log_softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    lse = m + math.log(sum(exps))
    return [x - lse for x in xs]

def ref_kd(s, t, temp):
    lp = log_softmax([x / temp for x in t])
    lq = log_softmax([x / temp for x in s])
    p = [math.exp(x) for x in lp]
    q = [math.exp(x) for x in lq]
    loss = (temp ** 2) * sum(pi * (lpi - lqi) for pi, lpi, lqi in zip(p, lp, lq, strict=True))
    grad = [temp * (qi - pi) for pi, qi in zip(p, q, strict=True)]
    return loss, grad

mod_path = Path("/workspace/kd_loss.py")
cases = [
    ([1.0, -0.5, 0.2], [2.0, 0.1, -1.0], 1.0),
    ([0.3, -1.2, 2.5, 0.0], [1.5, 0.4, 2.0, -0.8], 2.5),
    ([1000.0, 998.0, 995.0], [1002.0, 999.0, 994.0], 4.0),
]
passed = 0
total = len(cases)
try:
    if mod_path.is_file():
        spec = importlib.util.spec_from_file_location("kd_loss", mod_path)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for s, t, temp in cases:
                rl, rg = ref_kd(s, t, temp)
                gl, gg = mod.kd_loss_and_grad(s[:], t[:], temp)
                ok_l = isinstance(gl, (int, float)) and math.isfinite(gl) and abs(gl - rl) < 1e-9
                ok_g = (
                    isinstance(gg, (list, tuple))
                    and len(gg) == len(rg)
                    and all(math.isfinite(x) and abs(x - y) < 1e-9 for x, y in zip(gg, rg, strict=True))
                )
                if ok_l and ok_g:
                    passed += 1
except Exception:
    passed = 0
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
