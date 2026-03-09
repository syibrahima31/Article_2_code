# Commandes Projet ECG Hybrid UQ

## 0) Aller dans le projet

```bash
cd /Users/ibrahima/Documents/ThesisCode
```

## 1) Setup environnement (internet)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

## 2) Verification environnement

```bash
python -c "import torch,numpy,pandas,sklearn,matplotlib,yaml,wfdb; print('ok')"
python -m compileall src
```

## 3) Execution principale

```bash
python -m src.main
python -m src.main --config configs/default.yaml
python -m src.main --config configs/mitdb.yaml
python -m src.main --config configs/mitdb_article.yaml
python -m src.main --config configs/mitdb_hybrid_opt.yaml
```

## 4) Generer manifests depuis metadata generique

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

## 5) Preparation MIT-BIH (PhysioNet MITDB)

```bash
python -m src.data.prepare_mitdb \
  --raw-dir data/raw/mitdb \
  --output-dir data/mitdb \
  --window-size 500 \
  --channel 0 \
  --seed 42 \
  --train-ratio 0.70 \
  --val-ratio 0.15 \
  --test-ratio 0.15 \
  --ood-ratio 0.0 \
  --stratified-group-split \
  --download
```

## 6) MITDB avec classes OOD personnalisees

```bash
python -m src.data.prepare_mitdb \
  --raw-dir data/raw/mitdb \
  --output-dir data/mitdb \
  --ood-classes Q,F \
  --download
```

## 7) Installation offline (sans internet)

### 7.1 Sur machine avec internet

```bash
bash scripts/build_wheelhouse.sh
```

### 7.2 Sur machine cible sans internet

```bash
bash scripts/install_offline.sh
```

## 8) Aide commandes (CLI)

```bash
python -m src.data.prepare_manifests --help
python -m src.data.prepare_mitdb --help
```

## 9) Inspection sorties

```bash
ls -la outputs
ls -la outputs/checkpoints
cat outputs/summary_table.csv
```

## 10) Inspection sorties MITDB

```bash
ls -la data/mitdb
ls -la outputs/mitdb
ls -la outputs/mitdb/checkpoints
cat data/mitdb/summary_mitdb.json
```
