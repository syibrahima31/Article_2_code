# MITDB Guide (PhysioNet MIT-BIH Arrhythmia Database)

Dataset cible:
- PhysioNet MIT-BIH Arrhythmia Database (mitdb)

## 1. Objectif integration

Ce projet integre MITDB via:
- Download automatique WFDB (optionnel)
- Extraction de segments battement-centres
- Mapping des symboles vers classes AAMI
- Generation des manifests train/val/test/ood

Script principal:
- `src/data/prepare_mitdb.py`

## 2. Mapping labels

Mapping symbole annotation -> classe AAMI:
- `N, L, R, e, j -> N`
- `A, a, J, S -> S`
- `V, E -> V`
- `F -> F`
- `/, f, Q, | -> Q`

Mapping classe -> id:
- `N:0`
- `S:1`
- `V:2`
- `F:3`
- `Q:4`

Fichier exporte:
- `data/mitdb/label_map.json`

## 3. Commande preparation MITDB

```bash
python -m src.data.prepare_mitdb \
  --raw-dir data/raw/mitdb \
  --output-dir data/mitdb \
  --channel 0 \
  --window-size 500 \
  --seed 42 \
  --train-ratio 0.70 \
  --val-ratio 0.15 \
  --test-ratio 0.15 \
  --ood-ratio 0.0 \
  --stratified-group-split \
  --download
```

## 4. Fichiers generes

- `data/mitdb/segments/*.npy`
- `data/mitdb/metadata_mitdb.csv`
- `data/mitdb/train_manifest.csv`
- `data/mitdb/val_manifest.csv`
- `data/mitdb/test_manifest.csv`
- `data/mitdb/ood_manifest.csv`
- `data/mitdb/summary_mitdb.json`
- `data/mitdb/label_map.json`

## 5. Parametres cles

- `--window-size`
Nombre d'echantillons autour du battement annoté.

- `--channel`
Canal ECG a utiliser (MITDB contient generalement 2 canaux).

- `--ood-classes`
Liste des classes AAMI a marquer OOD (defaut: `Q`).
Exemple: `--ood-classes Q,F`.

- `--download/--no-download`
Controle telechargement automatique via `wfdb.dl_database`.

## 6. Execution sur MITDB

Utiliser la config dediee:

```bash
python -m src.main --config configs/mitdb.yaml
```

Profil entrainement type \"article\" (plus long et plus robuste):

```bash
python -m src.main --config configs/mitdb_article.yaml
```

Sorties par defaut:
- `outputs/mitdb/summary_table.csv`
- `outputs/mitdb/classification_report_*.json`
- `outputs/mitdb/*.png`
- `outputs/mitdb/checkpoints/*.pt`

## 7. Verification qualite apres preparation

1. Verifier que les manifests existent.
2. Verifier tailles split dans `summary_mitdb.json`.
3. Verifier distribution classes dans `metadata_mitdb.csv`.
4. Verifier absence fuite patient entre splits (patient_id = numero record).

## 8. Notes pratiques

- MITDB est desequilibre: prevoir analyse per-class.
- `Q` peut etre utilise comme OOD de base.
- Si tes resultats sont instables, essayer:
  - `window-size` different
  - `channel` 1
  - augmentation `mc_passes`
  - plus d'epoques et patience
