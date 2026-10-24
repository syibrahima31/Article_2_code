#!/usr/bin/env bash
# Prépare ThesisCode_inception_edl.zip pour Google Drive.
# Contient le code InceptionTime standard + EDL (deux modes en un seul zip).
# Lance depuis la racine : bash scripts/prepare_inception_edl_upload.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT="$ROOT/ThesisCode_inception_edl.zip"

echo "=== Préparation ThesisCode_inception_edl.zip ==="
rm -f "$OUTPUT"
cd "$ROOT"

zip -r "$OUTPUT" \
  src/ \
  configs/mitdb_inceptiontime_strict.yaml \
  scripts/train_inceptiontime_strict.py \
  notebooks/colab_inception_edl.ipynb \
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
echo "  src/                                   → tous les modèles (InceptionTimeStrict + EDL)"
echo "  configs/mitdb_inceptiontime_strict.yaml → config unique (changer model_type)"
echo "  scripts/train_inceptiontime_strict.py  → script unifié standard + EDL"
echo "  notebooks/colab_inception_edl.ipynb    → notebook Colab avec sélecteur de mode"
echo "  data/mitdb/                            → données MIT-BIH"
echo ""
echo "Upload ThesisCode_inception_edl.zip sur Drive"
echo "puis ouvre colab_inception_edl.ipynb dans Colab"
echo ""
echo "Dans le notebook, cellule 6 :"
echo "  MODEL_TYPE = 'standard'  →  InceptionTimeStrict + FocalLoss"
echo "  MODEL_TYPE = 'edl'       →  InceptionTimeEDL    + EDLLoss + incertitude"
