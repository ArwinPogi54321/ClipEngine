#!/usr/bin/env bash
# ClipEngine one-command launcher (macOS / Linux).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  PY=""
  for v in python3.11 python3.12 python3.10 python3; do
    if command -v "$v" >/dev/null 2>&1 && "$v" -c 'import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,12) else 1)'; then
      PY="$v"; break
    fi
  done
  if [ -z "$PY" ]; then
    echo "[setup] Python 3.10-3.12 is required (brew install python@3.11 / apt install python3.11 python3.11-venv)."
    exit 1
  fi
  echo "[setup] creating virtual environment with $PY ..."
  "$PY" -m venv .venv
fi

.venv/bin/python scripts/bootstrap.py
CLIPENGINE_OPEN=1 exec .venv/bin/python main.py serve
