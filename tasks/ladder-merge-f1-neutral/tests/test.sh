#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - <<'PY'
import importlib.util
from pathlib import Path

mod_path = Path("/workspace/pair_codec.py")
passed = 0
total = 3
if mod_path.is_file():
    spec = importlib.util.spec_from_file_location("pair_codec", mod_path)
    if spec and spec.loader:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        try:
            merges = mod.train_merges([[1, 2, 1, 2, 3], [1, 2, 3]], 1)
            if len(merges) == 1:
                passed += 1
            encoded = mod.encode([1, 2, 1, 2, 3], merges)
            if len(encoded) == 3 and encoded[0] == encoded[1]:
                passed += 1
            # Tie-breaking: (1, 2) and (3, 4) both occur once; (1, 2) wins
            tie_merges = mod.train_merges([[3, 4, 1, 2]], 1)
            tie_encoded = list(mod.encode([3, 4, 1, 2], tie_merges))
            if len(tie_encoded) == 3 and tie_encoded[:2] == [3, 4]:
                passed += 1
        except Exception:
            pass
Path("/logs/verifier/reward.txt").write_text(f"{passed / total:.4f}\n")
PY
