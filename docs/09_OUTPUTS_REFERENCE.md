# Outputs Reference (Detaillee)

Ce document reference exactement les sorties produites par le pipeline.

## 1. Dossier de sortie

Le dossier de sortie est controle par:
- `experiments.output_dir`

Exemples:
- `outputs/`
- `outputs/mitdb`
- `outputs/mitdb_article`

## 2. Sorties attendues quand un run est complet

### 2.1 Fichiers tabulaires et JSON

- `summary_table.csv`
Une ligne par modele execute.

- `classification_report_<model>.json`
Un rapport de metriques par modele.

- `classification_report.json`
Rapport principal (modele `hybrid` prioritaire).

### 2.2 Figures globales

- `confusion_matrix.png`
- `reliability_diagram.png`
- `risk_coverage.png`
- `ood_roc.png`
- `confidence_by_correctness.png`
- `entropy_id_vs_ood.png`
- `confidence_error_scatter.png`

### 2.3 Figures par modele

Pour chaque modele `m`:
- `confusion_matrix_<m>.png`
- `reliability_diagram_<m>.png`
- `risk_coverage_<m>.png`
- `ood_roc_<m>.png`
- `confidence_by_correctness_<m>.png`
- `entropy_id_vs_ood_<m>.png`
- `confidence_error_scatter_<m>.png`

### 2.4 Checkpoints

Dans `experiments.checkpoint_dir`:
- `<model>.pt`
- `deep_ensemble_member_<k>.pt`

## 3. Schema des fichiers JSON

Chaque `classification_report_<model>.json` contient:

- `accuracy`: accuracy globale (plus grand = mieux)
- `f1_macro`: F1 moyenne macro (plus grand = mieux)
- `brier`: score de Brier multiclasses (plus petit = mieux)
- `ece`: Expected Calibration Error (plus petit = mieux)
- `aurc`: Area Under Risk-Coverage (plus petit = mieux)
- `selective_accuracy`: accuracy en couverture fixee (plus grand = mieux)
- `error_detection_auroc`: capacite a detecter les erreurs (plus grand = mieux)
- `ood_auroc`: AUROC OOD vs ID (plus grand = mieux)
- `ood_aupr`: AUPR OOD vs ID (plus grand = mieux)
- `tnr_at_tpr95`: TNR au point TPR=95% pour OOD (plus grand = mieux)

## 4. Schema de `summary_table.csv`

Colonnes:
- `model`
- toutes les metriques JSON ci-dessus

But:
- comparaison directe entre `softmax`, `mc_dropout`, `deep_ensemble`, `edl`, `bnn`, `hybrid`.

## 5. Interpretation rapide

### 5.1 Performance predictive

Priorite:
- `f1_macro`
- `accuracy`

### 5.2 Calibration

Priorite:
- `ece` bas
- `brier` bas
- courbe `reliability_diagram` proche diagonale

### 5.3 Uncertainty quality

Priorite:
- `aurc` bas
- `error_detection_auroc` haut
- `selective_accuracy` haut

### 5.4 OOD detection

Priorite:
- `ood_auroc` haut
- `ood_aupr` haut
- `tnr_at_tpr95` haut

## 6. Cas "sorties partielles" (important)

Si le run est interrompu avant la fin:
- tu peux avoir quelques `classification_report_<model>.json`
- tu peux avoir les figures par ces modeles
- mais `summary_table.csv` peut manquer
- `classification_report.json` global peut manquer
- les figures globales peuvent manquer

C'est exactement ce qui arrive si une baseline suivante plante (par ex. OOM, interruption clavier, erreur data).

## 7. Diagnostic de completude

Commande:

```bash
ls -la outputs/mitdb_article
```

Run complet si au minimum present:
- `summary_table.csv`
- `classification_report.json`
- les 4 figures globales

## 8. Exemple (ton run actuel)

Tu as actuellement (au moins):
- `classification_report_softmax.json`
- `classification_report_mc_dropout.json`
- `classification_report_deep_ensemble.json`
- figures par ces 3 modeles
- checkpoints associes

Mais il manque encore des sorties finales agregees (`summary_table.csv`, global report), ce qui indique un run non termine.

## 9. Bonnes pratiques archive/resultats

Pour chaque run article:
1. conserver la config exacte (`configs/*.yaml`)
2. archiver tout le dossier de sortie
3. noter date, seed, machine, version code
4. comparer les runs via `summary_table.csv`
