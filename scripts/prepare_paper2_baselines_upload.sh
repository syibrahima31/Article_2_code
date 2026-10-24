#!/usr/bin/env bash
# Prépare ThesisCode_paper2_baselines.zip pour Google Drive.
# Contient le strict nécessaire aux baselines contrôlées du round 2 CNRIA
# (softmax + CE et MC-Dropout, même backbone / split / recette que le run EDL).
# Lance depuis la racine : bash scripts/prepare_paper2_baselines_upload.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT="$ROOT/ThesisCode_paper2_baselines.zip"

echo "=== Préparation ThesisCode_paper2_baselines.zip ==="
rm -f "$OUTPUT"
cd "$ROOT"

zip -r -q "$OUTPUT" \
  src/ \
  configs/paper2_softmax_ctrl.yaml \
  configs/paper2_mcdropout.yaml \
  scripts/train_inceptiontime_strict.py \
  scripts/paper2_baselines_dump.py \
  scripts/paper2_baselines_compare.py \
  scripts/paper2_reviewer_analysis.py \
  scripts/check_patient_duplicates.py \
  scripts/__init__.py \
  notebooks/colab_paper2_baselines.ipynb \
  requirements.txt \
  data/mitdb/ \
  data/raw/mitdb/*.hea \
  outputs/paper2_reviewer/alphas_val.npz \
  outputs/paper2_reviewer/alphas_test.npz \
  outputs/paper2_reviewer/alphas_ood.npz \
  --exclude "*/__pycache__/*" \
  --exclude "data/raw/mitdb/*.dat" \
  --exclude "data/raw/mitdb/*.atr" \
  --exclude "*.pyc"

SIZE=$(du -sh "$OUTPUT" | cut -f1)
echo ""
echo "=== Zip créé ==="
echo "Fichier : $OUTPUT"
echo "Taille  : $SIZE"
echo ""
echo "À faire :"
echo "  1. Déposer le zip sur Google Drive à la racine de MyDrive"
echo "  2. Ouvrir notebooks/colab_paper2_baselines.ipynb dans Colab"
echo "  3. Runtime > GPU T4, puis exécuter les cellules dans l'ordre"
echo ""
echo "Les caches EDL (alphas_*.npz) sont inclus : la comparaison finale"
echo "tourne donc directement sur Colab, sans rapatrier les checkpoints."
