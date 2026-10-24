#!/usr/bin/env bash
# Prépare ThesisCode_transformer_edl.zip pour Google Drive.
# Contient le code Transformer-EDL pour MIT-BIH.
# Lance depuis la racine : bash scripts/prepare_transformer_edl_upload.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT="$ROOT/ThesisCode_transformer_edl.zip"

echo "=== Préparation ThesisCode_transformer_edl.zip ==="
rm -f "$OUTPUT"
cd "$ROOT"

zip -r "$OUTPUT" \
  src/ \
  configs/mitdb_cat_edl.yaml \
  configs/mitdb_transformer_edl.yaml \
  scripts/train_inceptiontime_strict.py \
  notebooks/colab_transformer_edl.ipynb \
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
echo "  src/                               → modèles (dont TransformerEDL)"
echo "  configs/mitdb_transformer_edl.yaml → config Transformer-EDL"
echo "  scripts/train_inceptiontime_strict.py → script unifié (gère transformer_edl)"
echo "  notebooks/colab_transformer_edl.ipynb → notebook Colab"
echo "  data/mitdb/                        → données MIT-BIH"
echo ""
echo "Upload ThesisCode_transformer_edl.zip sur Drive"
echo "puis ouvre colab_transformer_edl.ipynb dans Colab"
