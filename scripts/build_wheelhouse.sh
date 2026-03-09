#!/usr/bin/env bash
set -euo pipefail

# Build local wheel cache (requires internet on the machine running this script).
# Usage: bash scripts/build_wheelhouse.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p wheelhouse
python3 -m pip download -r requirements.txt -d wheelhouse
python3 -m pip wheel -r requirements.txt -w wheelhouse

echo "Wheelhouse ready: $ROOT_DIR/wheelhouse"
