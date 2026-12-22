#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - <<'PY'
from pathlib import Path

root = Path("/workspace")
wrote = root.is_dir() and any(
    p.is_file() and p.stat().st_size > 0 and "__pycache__" not in p.parts and not p.name.startswith(".")
    for p in root.rglob("*")
)
Path("/logs/verifier/reward.txt").write_text("1.0000\n" if wrote else "0.0000\n")
PY
