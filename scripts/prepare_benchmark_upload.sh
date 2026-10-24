#!/usr/bin/env bash
# Builds ThesisBenchmark_colab.zip for the Article 4 unified benchmark.
# Run from anywhere: bash scripts/prepare_benchmark_upload.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUTPUT="$ROOT/ThesisBenchmark_colab.zip"

cd "$ROOT"
rm -f "$OUTPUT"

echo "=== Packaging the unified benchmark (Article 4) ==="

if [[ ! -f data/mitdb/train_manifest.csv ]]; then
  echo "ERROR: data/mitdb/ manifests missing. Run src/data/prepare_mitdb.py first." >&2
  exit 1
fi

zip -qr "$OUTPUT" \
  src/ \
  configs/mitdb_benchmark_unified.yaml \
  scripts/run_benchmark_grid.py \
  scripts/summarize_benchmark_grid.py \
  scripts/run_identifiability.py \
  notebooks/colab_benchmark_unified.ipynb \
  requirements.txt \
  pyproject.toml \
  data/mitdb/ \
  --exclude "*__pycache__*" \
  --exclude "*.pyc"

echo ""
echo "  file : $OUTPUT"
echo "  size : $(du -sh "$OUTPUT" | cut -f1)"
echo ""
echo "Next:"
echo "  1. upload $(basename "$OUTPUT") to Google Drive"
echo "  2. open notebooks/colab_benchmark_unified.ipynb in Colab (GPU runtime)"
echo "  3. results land in Drive under benchmark_unified/ and survive disconnects"
