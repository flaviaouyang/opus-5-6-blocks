#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - <<'PY'
import importlib.util
import math
from pathlib import Path

mod_path = Path("/workspace/tiled_norm.py")
passed = 0
total = 2
if mod_path.is_file():
    spec = importlib.util.spec_from_file_location("tiled_norm", mod_path)
    if spec and spec.loader:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        try:
            q = [[1.0, 0.5], [-0.5, 1.5], [0.2, -0.3], [0.8, 0.1]]
            k = [[0.5, -0.2], [1.2, 0.4], [-0.3, 0.9], [0.1, -0.7]]
            v = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
            out = mod.tiled_weighted_aggregate(q, k, v, block_size=2)
            # Dense reference
            d = math.sqrt(2.0)
            ref = []
            for qi in q:
                scores = [sum(a * b for a, b in zip(qi, kj)) / d for kj in k]
                m = max(scores)
                exps = [math.exp(s - m) for s in scores]
                s = sum(exps)
                w = [e / s for e in exps]
                ref.append([sum(w[j] * v[j][c] for j in range(len(v))) for c in range(2)])
            max_err = max(abs(out[i][c] - ref[i][c]) for i in range(4) for c in range(2))
            if max_err < 1e-6:
                passed += 1
            if max_err < 1e-9:
                passed += 1
        except Exception:
            pass
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
