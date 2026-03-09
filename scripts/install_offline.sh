#!/usr/bin/env bash
set -euo pipefail

# Offline install from local wheelhouse.
# Usage: bash scripts/install_offline.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -d wheelhouse ]]; then
  echo "Missing wheelhouse directory. Build it first on a machine with internet:"
  echo "  bash scripts/build_wheelhouse.sh"
  exit 1
fi

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --no-index --find-links wheelhouse -r requirements.txt

echo "Offline dependencies installed in .venv"
