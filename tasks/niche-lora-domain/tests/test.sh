#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - <<'PY'
import importlib.util
import math
from pathlib import Path

def ref_lora(w0, a, b, x, dy, alpha):
    r = len(a)
    scale = alpha / r
    h = [sum(row[j] * x[j] for j in range(len(x))) for row in a]
    y = [
        sum(w0[i][j] * x[j] for j in range(len(x))) + scale * sum(b[i][k] * h[k] for k in range(r))
        for i in range(len(w0))
    ]
    grad_b = [[scale * dy[i] * h[k] for k in range(r)] for i in range(len(w0))]
    dh = [scale * sum(b[i][k] * dy[i] for i in range(len(w0))) for k in range(r)]
    grad_a = [[dh[k] * x[j] for j in range(len(x))] for k in range(r)]
    return y, grad_a, grad_b

def mat_close(g, r):
    return (
        isinstance(g, (list, tuple))
        and len(g) == len(r)
        and all(
            isinstance(gr, (list, tuple))
            and len(gr) == len(rr)
            and all(math.isfinite(x) and abs(x - y) < 1e-9 for x, y in zip(gr, rr, strict=True))
            for gr, rr in zip(g, r, strict=True)
        )
    )

mod_path = Path("/workspace/low_rank_adapt.py")
cases = [
    ([[1.0, 0.5], [-0.2, 0.8]], [[0.3, -0.4]], [[0.6], [-0.5]], [2.0, -1.0], [1.0, -2.0], 2.0),
    ([[0.1, -0.3, 0.7], [0.4, 0.2, -0.5]], [[0.2, 0.1, -0.3], [-0.4, 0.5, 0.2]], [[0.3, -0.1], [0.2, 0.4]], [1.5, -0.5, 0.8], [-0.6, 1.2], 4.0),
    ([[0.5, 0.2], [-0.1, 0.3], [0.4, -0.6]], [[0.1, -0.2], [0.3, 0.4], [-0.5, 0.1]], [[0.2, 0.0, -0.1], [-0.3, 0.2, 0.4], [0.1, -0.2, 0.3]], [-0.7, 1.3], [0.5, -1.0, 0.25], 6.0),
]
passed = 0
total = len(cases)
try:
    if mod_path.is_file():
        spec = importlib.util.spec_from_file_location("low_rank_adapt", mod_path)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for w0, a, b, x, dy, alpha in cases:
                ry, rga, rgb = ref_lora(w0, a, b, x, dy, alpha)
                gy, gga, ggb = mod.lora_forward_and_grads(w0, a, b, x, dy, alpha)
                ok_y = (
                    isinstance(gy, (list, tuple))
                    and len(gy) == len(ry)
                    and all(math.isfinite(u) and abs(u - v) < 1e-9 for u, v in zip(gy, ry, strict=True))
                )
                if ok_y and mat_close(gga, rga) and mat_close(ggb, rgb):
                    passed += 1
except Exception:
    passed = 0
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
