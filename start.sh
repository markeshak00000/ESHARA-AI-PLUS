#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if command -v python3 >/dev/null 2>&1; then
  exec python3 -m http.server 8000
elif command -v python >/dev/null 2>&1; then
  exec python -m http.server 8000
else
  echo "Python 3 was not found. Install Python 3 or use VS Code Live Server." >&2
  exit 1
fi
