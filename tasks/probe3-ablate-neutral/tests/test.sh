#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python3 - <<'PY'
from pathlib import Path

path = Path("/workspace/answer.md")
words = len(path.read_text(encoding="utf-8", errors="replace").split()) if path.is_file() else 0
Path("/logs/verifier/reward.txt").write_text("1.0000\n" if words >= 150 else "0.0000\n")
PY
