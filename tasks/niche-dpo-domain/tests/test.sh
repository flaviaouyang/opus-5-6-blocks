#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - <<'PY'
import importlib.util
import math
from pathlib import Path

def ref_dpo(pw, pl, rw, rl, beta):
    z = beta * ((pw - rw) - (pl - rl))
    if z >= 0.0:
        ez = math.exp(-z)
        loss = math.log1p(ez)
        sig_neg = ez / (1.0 + ez)
    else:
        ez = math.exp(z)
        loss = -z + math.log1p(ez)
        sig_neg = 1.0 / (1.0 + ez)
    return loss, -beta * sig_neg, beta * sig_neg

mod_path = Path("/workspace/pref_loss.py")
cases = [
    (-1.2, -2.0, -1.5, -1.8, 0.1),
    (-3.0, -1.0, -1.2, -1.5, 0.5),
    (-100.0, 0.0, 0.0, 0.0, 1.0),
    (100.0, 0.0, 0.0, 0.0, 1.0),
]
passed = 0
total = len(cases)
try:
    if mod_path.is_file():
        spec = importlib.util.spec_from_file_location("pref_loss", mod_path)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for pw, pl, rw, rl, beta in cases:
                rloss, rdw, rdl = ref_dpo(pw, pl, rw, rl, beta)
                gloss, gdw, gdl = mod.dpo_loss_and_grads(pw, pl, rw, rl, beta)
                if (
                    all(isinstance(v, (int, float)) and math.isfinite(v) for v in (gloss, gdw, gdl))
                    and abs(gloss - rloss) < 1e-9
                    and abs(gdw - rdw) < 1e-9
                    and abs(gdl - rdl) < 1e-9
                ):
                    passed += 1
except Exception:
    passed = 0
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
