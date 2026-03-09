# Documentation Complete ECG Hybrid UQ

Ce dossier contient la documentation complete du projet `ecg-hybrid-uq`.

## Plan de lecture

- `docs/01_QUICKSTART.md`
Point d'entree rapide: installation, execution, commandes frequentes.

- `docs/02_CONFIGURATION_REFERENCE.md`
Reference exhaustive de `configs/default.yaml` et impact de chaque parametre.

- `docs/03_DATA_AND_MANIFESTS.md`
Pipeline donnees, mode synthetique, mode reel via manifests, split patient-aware.

- `docs/04_ARCHITECTURE_TRAINING_METRICS.md`
Details techniques sur modeles, losses, entrainement, calibration, UQ, OOD.

- `docs/05_OUTPUTS_AND_REPORTING.md`
Artefacts produits, interpretation, structure des resultats et workflow d'analyse.

- `docs/06_TROUBLESHOOTING.md`
Guide de diagnostic: install, OpenMP, data, training, metriques, numerique.

- `docs/07_DEVELOPER_GUIDE.md`
Guide pour contribuer, etendre modeles/metriques/plots, et valider les changements.

- `docs/08_MITDB_GUIDE.md`
Guide specifique pour utiliser PhysioNet MIT-BIH (download, extraction segments, manifests, training).

- `docs/09_OUTPUTS_REFERENCE.md`
Reference detaillee de toutes les sorties (schema, interpretation, cas run partiel).

## Liens rapides

- Fichier principal d'entree: `src/main.py`
- Config par defaut: `configs/default.yaml`
- Runner d'experiences: `src/training/experiments.py`
- Data pipeline: `src/data_pipeline.py`
- Generation manifests: `src/data/prepare_manifests.py`
- Generation MITDB: `src/data/prepare_mitdb.py`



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