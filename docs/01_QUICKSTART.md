# Quickstart

## 1. Prerequis

- Python `>=3.10` (valide actuellement avec Python 3.13)
- macOS/Linux/WSL
- Espace disque pour `outputs/` et checkpoints

## 2. Installation standard (internet)

```bash
cd /Users/ibrahima/Documents/ThesisCode
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

## 3. Installation offline (sans internet)

### Machine avec internet

```bash
cd /Users/ibrahima/Documents/ThesisCode
bash scripts/build_wheelhouse.sh
```

### Machine cible (sans internet)

Copier `wheelhouse/` dans le projet puis:

```bash
cd /Users/ibrahima/Documents/ThesisCode
bash scripts/install_offline.sh
source .venv/bin/activate
```

## 4. Execution complete des experiences

```bash
cd /Users/ibrahima/Documents/ThesisCode
source .venv/bin/activate
python -m src.main
```

Le script lance automatiquement les modeles declares dans `configs/default.yaml`:

- `softmax`
- `mc_dropout`
- `deep_ensemble`
- `edl`
- `bnn`
- `hybrid`

## 5. Commandes utiles

Verifier imports:

```bash
python -c "import torch,numpy,pandas,sklearn,matplotlib,yaml; print('ok')"
```

Compiler rapidement le code:

```bash
python -m compileall src
```

Generer manifests depuis metadata:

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

## 6. Ou regarder les resultats

- Tableau comparatif: `outputs/summary_table.csv`
- Rapports JSON: `outputs/classification_report_<model>.json`
- Rapport principal: `outputs/classification_report.json`
- Figures globales: `outputs/confusion_matrix.png`, `outputs/reliability_diagram.png`, `outputs/risk_coverage.png`, `outputs/ood_roc.png`
- Figures par modele: `outputs/*_<model>.png`
- Checkpoints: `outputs/checkpoints/*.pt`

## 7. Workflow recommande (debut de projet)

1. Lancer en mode synthetique pour valider la pipeline.
2. Passer en mode `manifest` avec un petit subset reel.
3. Verifier les manifests et la coherence labels/classes.
4. Ajuster la config et relancer toutes les baselines.
5. Exploiter `summary_table.csv` et les figures pour comparaison scientifique.
