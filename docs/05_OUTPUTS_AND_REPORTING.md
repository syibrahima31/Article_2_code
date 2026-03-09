# Outputs And Reporting

Ce document decrit tous les artefacts produits par la pipeline.

## 1. Repertoire de sortie

Par defaut: `outputs/`.

Controle via config:
- `experiments.output_dir`
- `experiments.checkpoint_dir`

## 2. Fichiers tabulaires

### 2.1 `summary_table.csv`

Contient une ligne par modele avec:
- `model`
- `accuracy`
- `f1_macro`
- `brier`
- `ece`
- `aurc`
- `selective_accuracy`
- `error_detection_auroc`
- `ood_auroc`
- `ood_aupr`
- `tnr_at_tpr95`

Usage:
- comparaison transversale des baselines.
- base pour tableaux de publication.

## 3. Rapports JSON

- `classification_report_<model>.json`
Un rapport par modele.

- `classification_report.json`
Rapport principal.
Selection: `hybrid` si present, sinon premier modele de la liste.

## 4. Figures globales

- `confusion_matrix.png`
- `reliability_diagram.png`
- `risk_coverage.png`
- `ood_roc.png`

Ces figures correspondent au modele principal (`hybrid` prioritaire).

## 5. Figures par modele

Pour chaque modele `m`:
- `confusion_matrix_<m>.png`
- `reliability_diagram_<m>.png`
- `risk_coverage_<m>.png`
- `ood_roc_<m>.png`

## 6. Checkpoints

- `outputs/checkpoints/<model>.pt`
- `outputs/checkpoints/deep_ensemble_member_<i>.pt`

Stocke le meilleur etat selon `f1_macro` validation.

## 7. Lecture scientifique rapide

### 7.1 Performance classification

Regarder prioritairement:
- `f1_macro`
- `accuracy`

### 7.2 Calibration

Regarder:
- `ece` plus faible
- `brier` plus faible
- forme de `reliability_diagram`

### 7.3 Selective prediction et detection erreur

Regarder:
- `aurc` plus faible
- `selective_accuracy` plus elevee
- `error_detection_auroc` plus elevee

### 7.4 OOD

Regarder:
- `ood_auroc` plus elevee
- `ood_aupr` plus elevee
- `tnr_at_tpr95` plus elevee

## 8. Workflow rapport de these/article

1. Garder une copie des configs utilisees par run.
2. Archiver `summary_table.csv` par experiment set.
3. Exporter les figures par modele.
4. Construire tableau final comparatif.
5. Documenter seed et version code.

## 9. Tracabilite recommande

Ajouter pour chaque run:
- hash git (si repo versionne)
- date run
- chemin data source
- config exact
- machine/device

## 10. Script d'analyse post-run (suggestion)

Tu peux ajouter un script `src/evaluation/postprocess.py` pour:
- concatener plusieurs `summary_table.csv`
- calculer moyenne/std sur plusieurs seeds
- generer radar/bar charts comparatifs
