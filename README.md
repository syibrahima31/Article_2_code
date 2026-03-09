# ECG Hybrid UQ (BNN + EDL)

Base de code initiale pour le plan `plan.md`.

Documentation complete:
- `docs/INDEX.md`

## Lancer

```bash
python -m src.main
```

## Multi-seed

Lancer plusieurs seeds automatiquement:

```bash
bash scripts/run_multiseed.sh
```

Agreger les resultats (`mean +- std`):

```bash
python scripts/summarize_multiseed.py
```

## Environnement

Creation du venv:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Installation standard (avec internet):

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

Installation offline (wheels locaux):

1. Sur une machine avec internet, dans le projet:
```bash
bash scripts/build_wheelhouse.sh
```
2. Copier le dossier `wheelhouse/` vers la machine cible.
3. Sur la machine cible:
```bash
bash scripts/install_offline.sh
```

Ce script entraîne et compare: `softmax`, `mc_dropout`, `deep_ensemble`, `edl`, `bnn`, `hybrid`.
Les résultats sont exportés dans `outputs/`:
- `summary_table.csv`
- `classification_report_<model>.json`
- `classification_report.json` (modèle `hybrid` si présent)
- `confusion_matrix.png`
- `reliability_diagram.png`
- `risk_coverage.png`
- `ood_roc.png`
- `confusion_matrix_<model>.png`
- `reliability_diagram_<model>.png`
- `risk_coverage_<model>.png`
- `ood_roc_<model>.png`
- checkpoints dans `outputs/checkpoints/`

## Dataset Reel (Manifest)

Dans `configs/default.yaml`, mettre:
- `data.dataset_type: "manifest"`
- `data.manifest_root`: dossier racine des manifests
- `data.train_manifest`, `data.val_manifest`, `data.test_manifest`, `data.ood_manifest`

Chaque manifest CSV doit contenir:
- `signal_path`: chemin vers un signal (`.npy`, `.csv`, ou `.txt`)
- `label`: identifiant de classe entier

### Generer les manifests automatiquement

Preparer un `metadata.csv` avec:
- `signal_path` (obligatoire)
- `label` (obligatoire)
- `patient_id` (optionnel mais recommande pour split patient-aware)
- `is_ood` (optionnel, bool: si present, sert a definir OOD explicitement)

Commande:

```bash
python -m src.data.prepare_manifests \
  --metadata data/metadata.csv \
  --output-dir data \
  --seed 42 \
  --train-ratio 0.70 \
  --val-ratio 0.15 \
  --test-ratio 0.15 \
  --ood-ratio 0.0 \
  --stratified-group-split
```

Options utiles:
- `--stratified-group-split` (defaut): split patient-aware avec equilibrage des labels.
- `--no-stratified-group-split`: split patient-aware sans stratification des labels.

Sorties:
- `data/train_manifest.csv`
- `data/val_manifest.csv`
- `data/test_manifest.csv`
- `data/ood_manifest.csv`

### Utiliser PhysioNet MIT-BIH Arrhythmia Database (MITDB)

Preparation automatique depuis MITDB:

```bash
python -m src.data.prepare_mitdb \
  --raw-dir data/raw/mitdb \
  --output-dir data/mitdb \
  --window-size 500 \
  --channel 0 \
  --stratified-group-split \
  --download
```

Puis lancer l'entrainement/evaluation avec la config dediee:

```bash
python -m src.main --config configs/mitdb.yaml
```

Le script MITDB genere:
- `data/mitdb/metadata_mitdb.csv`
- `data/mitdb/train_manifest.csv`
- `data/mitdb/val_manifest.csv`
- `data/mitdb/test_manifest.csv`
- `data/mitdb/ood_manifest.csv`
- `data/mitdb/summary_mitdb.json`

## Contenu

- `src/data_pipeline.py`: pipeline de données (synthétique + manifest dataset réel)
- `src/models/`: backbone, couche bayésienne, tête EDL, modèle hybride
- `src/models/baselines.py`: modèles baseline obligatoires
- `src/losses/hybrid_loss.py`: loss EDL + KL
- `src/training/experiments.py`: runner d'expériences multi-modèles
- `src/evaluation/metrics.py`: accuracy, F1 macro, Brier, ECE
- `src/evaluation/plots.py`: figures confusion/calibration/risk/OOD
- `src/uq/metrics.py`: incertitudes + métriques UQ/OOD (AURC, OOD AUROC, etc.)
