#!/usr/bin/env bash
# Prépare ThesisCode_conformal.zip pour Google Drive.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT="$ROOT/ThesisCode_conformal.zip"
echo "=== Préparation ThesisCode_conformal.zip ==="
rm -f "$OUTPUT"; cd "$ROOT"
zip -r "$OUTPUT" \
  src/ \
  configs/mitdb_conformal.yaml \
  scripts/train_conformal.py \
  notebooks/colab_conformal.ipynb \
  requirements.txt \
  data/mitdb/ \
  --exclude "src/__pycache__/*" --exclude "src/*/__pycache__/*" \
  --exclude "src/*/*/__pycache__/*" --exclude "*.pyc"
SIZE=$(du -sh "$OUTPUT" | cut -f1)
echo ""; echo "Fichier : $OUTPUT"; echo "Taille  : $SIZE"
echo "Upload sur Drive puis ouvre colab_conformal.ipynb"
