# Real ECG Data Format

Use manifest CSV files with columns:
- signal_path
- label

See templates in `data/templates/`.

Signals supported:
- `.npy` (recommended)
- `.csv`
- `.txt`

To generate manifests from a metadata file:

```bash
python -m src.data.prepare_manifests \
  --metadata data/metadata.csv \
  --output-dir data \
  --stratified-group-split
```

See `data/templates/metadata_template.csv` for expected metadata columns.

MITDB direct preparation:

```bash
python -m src.data.prepare_mitdb --raw-dir data/raw/mitdb --output-dir data/mitdb --download
```
