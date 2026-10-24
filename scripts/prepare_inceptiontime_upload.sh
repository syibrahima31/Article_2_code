#!/usr/bin/env bash
# Prépare ThesisCode_inceptiontime.zip pour Google Drive.
# Contient uniquement les fichiers nécessaires à l'InceptionTime strict.
# Lance depuis la racine : bash scripts/prepare_inceptiontime_upload.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT="$ROOT/ThesisCode_inceptiontime.zip"

echo "=== Préparation ThesisCode_inceptiontime.zip ==="
rm -f "$OUTPUT"
cd "$ROOT"

zip -r "$OUTPUT" \
  src/ \
  configs/mitdb_inceptiontime_strict.yaml \
  scripts/train_inceptiontime_strict.py \
  notebooks/colab_inceptiontime_optimized.ipynb \
  requirements.txt \
  data/mitdb/ \
  --exclude "src/__pycache__/*" \
  --exclude "src/*/__pycache__/*" \
  --exclude "src/*/*/__pycache__/*" \
  --exclude "*.pyc"

SIZE=$(du -sh "$OUTPUT" | cut -f1)
echo ""
echo "=== Zip créé ==="
echo "Fichier : $OUTPUT"
echo "Taille  : $SIZE"
echo ""
echo "Contenu :"
echo "  src/                              → tous les modèles + pipeline"
echo "  configs/mitdb_inceptiontime_strict.yaml"
echo "  scripts/train_inceptiontime_strict.py"
echo "  notebooks/colab_inceptiontime_optimized.ipynb"
echo "  data/mitdb/                       → données MIT-BIH"
echo ""
echo "Upload ThesisCode_inceptiontime.zip sur Drive"
echo "puis ouvre colab_inceptiontime_optimized.ipynb dans Colab"
