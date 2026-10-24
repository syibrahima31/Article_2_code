#!/usr/bin/env bash
# Prépare un zip ThesisCode_colab.zip prêt à uploader sur Google Drive.
# Lance depuis la racine du projet : bash scripts/prepare_drive_upload.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT="$ROOT/ThesisCode_colab.zip"

echo "=== Préparation du zip pour Google Drive ==="
echo "Racine : $ROOT"

# Supprime un zip précédent
rm -f "$OUTPUT"

cd "$ROOT"

zip -r "$OUTPUT" \
  src/ \
  configs/ \
  scripts/ \
  notebooks/ \
  requirements.txt \
  pyproject.toml \
  data/mitdb/ \
  --exclude "src/__pycache__/*" \
  --exclude "src/*/__pycache__/*" \
  --exclude "src/*/*/__pycache__/*" \
  --exclude "scripts/__pycache__/*" \
  --exclude "configs/generated/*" \
  --exclude "*.pyc"

SIZE=$(du -sh "$OUTPUT" | cut -f1)
echo ""
echo "=== Zip créé ==="
echo "Fichier : $OUTPUT"
echo "Taille  : $SIZE"
echo ""
echo "Structure incluse :"
echo "  src/          → code Python (tous les backbones + InceptionTime strict)"
echo "  configs/      → tous les configs (resnet, inception, xresnet, convnext, transformer, inceptiontime_strict)"
echo "  scripts/      → run_multiseed.sh + train_inceptiontime_strict.py + summarize_multiseed.py"
echo "  notebooks/    → colab_resnet_experiments.ipynb + colab_inceptiontime_strict.ipynb"
echo "  data/mitdb/   → données MIT-BIH préparées (manifests + segments)"
echo "  requirements.txt"
echo ""
echo "Upload ThesisCode_colab.zip sur Google Drive puis ouvre le notebook voulu :"
echo "  • colab_inceptiontime_strict.ipynb  → InceptionTime paper strict (5 seeds ensemble)"
echo "  • colab_resnet_experiments.ipynb    → ResNet/Inception/XResNet/ConvNeXt/Transformer"
