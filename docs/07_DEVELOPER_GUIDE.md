# Developer Guide

Guide pour contribuer proprement au code et l'etendre sans casser la pipeline.

## 1. Organisation du code

- `src/main.py`
Orchestrateur principal: charge config, cree dataloaders, lance experiences.

- `src/data_pipeline.py`
Couche donnees runtime: synthetic + manifest.

- `src/data/prepare_manifests.py`
Outil CLI pour construire les manifests train/val/test/ood.

- `src/models/`
Composants modeles: backbone, bayesian layer, EDL head, baselines, hybride.

- `src/losses/`
Losses specialisees (EDL+KL hybride).

- `src/training/experiments.py`
Boucle d'entrainement, early stopping, checkpoints, evaluation, export.

- `src/evaluation/`
Metriques de classification/calibration et generation de figures.

- `src/uq/`
Metriques d'incertitude et OOD.

- `src/utils/`
Chargement config, seed/reproducibilite.

## 2. Contrat minimal des modeles

Les modeles appeles par `experiments.py` doivent retourner un dictionnaire.

Cas CE:
- cles minimales: `logits`, `probs`

Cas EDL:
- cles minimales: `alpha`, `probs`

Cas bayesien:
- cles minimales: `probs`, `kl`
- si CE+KL: `logits` aussi

## 3. Ajouter une nouvelle baseline

1. Ajouter la classe dans `src/models/baselines.py`.
2. Exporter dans `src/models/__init__.py`.
3. Etendre `_build_model` dans `src/training/experiments.py`.
4. Etendre `_loss_for_model` si nouvelle loss.
5. Ajuster `_predict_probs` si inference particuliere.
6. Ajouter le nom dans `experiments.names`.
7. Verifier presence des artefacts et metriques.

## 4. Ajouter une nouvelle metrique

1. Ajouter fonction dans `src/evaluation/metrics.py` ou `src/uq/metrics.py`.
2. Integrer dans `_final_metrics` (`src/training/experiments.py`).
3. Verifier export JSON/CSV.
4. Documenter dans `docs/05_OUTPUTS_AND_REPORTING.md`.

## 5. Ajouter une nouvelle figure

1. Ajouter routine dans `src/evaluation/plots.py`.
2. Appeler dans `_save_per_model_artifacts`.
3. Ajouter version globale si necessaire.
4. Mettre a jour `README.md` et docs.

## 6. Changer le backbone

Backbone actuel: MLP dense dans `src/models/backbone.py`.

Pour passer a CNN1D:
- Adapter `ECGBackbone.forward` pour retourner un embedding 2D `[batch, hidden_dim]`.
- Maintenir compatibilite avec `BayesianLinear` et heads existantes.

## 7. Reproductibilite

Utiliser `src/utils/reproducibility.py`.

Conseils:
- Garder `seed` fixe pendant debug.
- Evaluer sur plusieurs seeds pour rapport final.
- Archiver config + outputs par run.

## 8. Validation avant merge

Checklist:
- `python -m compileall src`
- run court sur synthetic
- verification `outputs/summary_table.csv`
- verification figures et checkpoints
- verification qu'aucune regression doc/config n'est introduite

## 9. Dette technique connue

- `src/training/trainer.py` est un ancien runner non utilise par `src/main.py`.
- Backbone simplifie, peu representatif d'un pipeline ECG SOTA.
- Pas encore de tests unitaires automatises.

## 10. Roadmap technique suggeree

1. Ajouter tests unitaires `pytest`.
2. Ajouter tracking experiment (MLflow/W&B/local JSONL).
3. Ajouter config multi-run (grid/seeds).
4. Ajouter evaluation confidence intervals sur metriques.
5. Ajouter export rapport PDF/HTML automatique.
