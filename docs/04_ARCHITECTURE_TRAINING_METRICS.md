# Architecture Training Metrics

Ce document couvre le coeur technique du projet.

## 1. Entree et sortie

Entree:
- Signal ECG 1D de longueur `input_length`.

Sortie:
- Distribution de probabilites sur `num_classes`.
- Scores d'incertitude derives (selon modele et protocole inference).

## 2. Modeles implementes

Definitions dans `src/models/`.

### 2.1 softmax

Fichier: `src/models/baselines.py` (`DeterministicSoftmaxModel`).

Pipeline:
- `ECGBackbone`
- `Linear` logits
- `softmax`

### 2.2 mc_dropout

Fichier: `src/models/baselines.py` (`MCDropoutModel`).

Pipeline:
- `ECGBackbone`
- `Dropout`
- `Linear`
- `softmax`

Inference:
- Plusieurs passes stochastiques, moyenne des probabilites.

### 2.3 deep_ensemble

Implementation dans `src/training/experiments.py`.

Principe:
- Entraine `ensemble_size` modeles `softmax` avec seeds differentes.
- Inference par moyenne des probabilites membres.

### 2.4 edl

Fichier: `src/models/baselines.py` (`EDLOnlyModel`) + `src/models/edl_head.py`.

Pipeline:
- `ECGBackbone`
- `EDLHead` -> `evidence`
- `alpha = evidence + 1`
- `probs = alpha / sum(alpha)`

### 2.5 bnn

Fichier: `src/models/baselines.py` (`BNNOnlyModel`) + `src/models/bayesian_layers.py`.

Pipeline:
- `ECGBackbone`
- `BayesianLinear`
- `softmax`

Renvoie:
- `logits`, `probs`, `kl`

### 2.6 hybrid

Fichier: `src/models/hybrid_model.py`.

Pipeline:
- `ECGBackbone`
- `BayesianLinear`
- `ReLU`
- `EDLHead`
- `probs` + `kl`

Objectif:
- Combiner effets bayesiens (epistemique) et evidence (aleatoire).

## 3. Couches et composants internes

### 3.1 Backbone

Fichier: `src/models/backbone.py`.

Actuellement:
- MLP dense simple.
- Facile a remplacer par CNN1D/Transformer ECG.

### 3.2 BayesianLinear

Fichier: `src/models/bayesian_layers.py`.

Mecanisme:
- Parametres variationnels `mu`, `rho`.
- `sigma = softplus(rho)`.
- Reparameterization trick pour echantillonner poids et biais.
- Calcul KL vs prior gaussien isotrope.

### 3.3 EDL Head

Fichier: `src/models/edl_head.py`.

Mecanisme:
- `evidence = Softplus(fc(x))`.
- `alpha = evidence + 1`.

## 4. Losses

### 4.1 Classification CE

Utilisee pour:
- `softmax`
- `mc_dropout`
- `deep_ensemble`

### 4.2 EDL loss

Implementation:
- `src/training/experiments.py::_edl_loss`
- `src/losses/hybrid_loss.py`

Termes:
- Erreur entre `one_hot(y)` et `alpha/sum(alpha)`.
- Regularisation de variance Dirichlet.

### 4.3 CE + beta * KL

Utilisee pour `bnn`.

### 4.4 EDL + beta * KL

Utilisee pour `hybrid`.

### 4.5 Annealing beta

Fonction `_beta`:
- `beta = 0` pendant `phase1_epochs`.
- Augmentation lineaire jusqu'a `beta_max` sur `beta_warmup_epochs`.

## 5. Entrainement

Fichier central: `src/training/experiments.py`.

Flux:
1. Construction modele.
2. Loop epoch.
3. Train step mini-batch.
4. Evaluation validation.
5. Early stopping sur `val_f1`.
6. Sauvegarde checkpoint meilleur modele.
7. Evaluation test + OOD.
8. Export metrics et figures.

## 6. Early stopping et checkpoints

- Critere: `f1_macro` validation.
- Condition amelioration: `val_f1 > best + early_stopping_min_delta`.
- Arret: `stale_epochs >= early_stopping_patience`.
- Rechargement final du meilleur checkpoint.

Checkpoints:
- `outputs/checkpoints/<model>.pt`
- `outputs/checkpoints/deep_ensemble_member_<i>.pt`

## 7. Inference MC

Pour `mc_dropout`, `bnn`, `hybrid`:
- `mc_passes` passes stochastiques.
- moyenne probabilites comme prediction finale.

## 8. Metriques classification et calibration

Fichier: `src/evaluation/metrics.py`.

- `accuracy`
- `f1_macro`
- `brier`
- `ece`

## 9. Metriques UQ et OOD

Fichier: `src/uq/metrics.py`.

- `aurc`
- `selective_accuracy`
- `error_detection_auroc`
- `ood_auroc`
- `ood_aupr`
- `tnr_at_tpr95`

Notes implementation:
- `aurc` utilise `np.trapezoid` avec fallback `np.trapz`.

## 10. Figures generees

Fichier: `src/evaluation/plots.py`.

- Confusion matrix
- Reliability diagram
- Risk-coverage curve
- OOD ROC

Exports:
- version globale
- version par modele (`_<model>.png`)

## 11. Limitations actuelles

- Backbone tres simple (MLP).
- Pas de split temporel explicite par date de collecte.
- Pas de calibration post-hoc (temperature scaling, isotonic).
- Pas de conformal prediction natif.

## 12. Extensibilite recommandee

- Remplacer backbone par CNN1D profond ECG.
- Ajouter post-hoc calibration sur validation.
- Ajouter detection drift de distribution.
- Ajouter explainability par saliency ou attribution temporelle.
