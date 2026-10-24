# Thèse — Quantification d'incertitude pour la classification ECG

Code, articles, manuscrit et livre de la thèse d'Ibrahima Sy (CRISIN'2D/LTISI, EPT Thiès).

## Organisation

| Dossier | Contenu |
|---|---|
| `src/` | bibliothèque Python : données MIT-BIH, modèles (BNN, EDL, InceptionTime, conformal…), entraînement, métriques |
| `scripts/` | expériences et figures des articles (`train_*`, `run_*`, `make_*_figures.py`) |
| `configs/` | configurations YAML des expériences |
| `notebooks/` | notebooks Colab (GPU) ; `archive/` = papiers abandonnés |
| `data/` | MIT-BIH brut et segments (non versionné) |
| `outputs/` | résultats, checkpoints et caches (non versionné) ; `mitdb_conformal/` = checkpoints de l'article 04 |
| `papers/` | articles numérotés 01–07 (voir `papers/README.md`) |
| `thesis/` | manuscrit (classe yathesis) ; `comite/` = rapport et suivi du comité de thèse |
| `book_uq/` | livre « Quantification d'incertitude » (LaTeX, `make`) |
| `docs/` | documentation technique (`INDEX.md`) ; `archive/` = anciens plans et commandes |

## Articles

| # | Article | Statut |
|---|---|---|
| 01 | Survey UQ pour l'ECG — ICICT 2026 | publié |
| 02 | Modèle hybride bayésien-évidentiel — CARI 2026 | publié |
| 03 | InceptionTime-EDL — IEEE CNRIA 2026 | publié |
| 04 | Conformal EDL — INTELSYST 2026 | publié |
| 05 | Benchmark unifié | en cours |
| 06 | Identifiabilité de la décomposition | en cours |
| 07 | Couverture conditionnelle par groupe | prêt à soumettre |

## Environnement

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch,numpy,pandas,sklearn,matplotlib,yaml,wfdb; print('ok')"
```

Installation hors ligne : `scripts/build_wheelhouse.sh` puis `scripts/install_offline.sh`.

## Lancer

```bash
python -m src.main --config configs/mitdb.yaml   # entraînement de base
bash scripts/run_multiseed.sh                    # 5 seeds
python scripts/summarize_multiseed.py            # moyenne ± écart-type
```

Les commandes propres à chaque article sont dans le README de son dossier `papers/NN_*/`.

## Compiler

```bash
cd thesis && latexmk                 # manuscrit
cd book_uq && make                   # livre
cd papers/NN_*/camera_ready && latexmk -pdf <fichier>.tex
```
