# Reference Configuration

Fichier de reference: `configs/default.yaml`.

## Structure globale

- `seed`
- `device`
- `model`
- `training`
- `data`
- `experiments`

## seed

- `seed: int`
- Role: reproductibilite de l'initialisation, sampling et split synthetique.
- Utilise dans `src/main.py` via `set_seed`.

## device

- `device: "cpu" | "cuda"`
- Si `cuda` est demande mais indisponible, fallback automatique en CPU.

## model

- `input_length`
Longueur finale du signal 1D en entree.

- `num_classes`
Nombre de classes de classification.

- `hidden_dim`
Dimension du backbone dense.

- `bayes_hidden_dim`
Dimension intermediaire dans le modele hybride (`BayesianLinear -> ReLU -> EDL`).

- `dropout`
Probabilite de dropout utilisee par `MCDropoutModel`.

## training

- `epochs`
Nombre max d'epoques.

- `batch_size`
Batch size pour train/val/test/ood.

- `lr`
Learning rate Adam.

- `beta_max`
Poids maximal de la regularisation KL pour BNN/hybride.

- `beta_warmup_epochs`
Nombre d'epoques de montee de `beta` apres la phase 1.

- `phase1_epochs`
Nombre d'epoques avec `beta=0` avant activation progressive de KL.

- `early_stopping_patience`
Nombre d'epoques sans amelioration F1 val avant arret.

- `early_stopping_min_delta`
Gain minimum de F1 val pour considerer une amelioration.

## data

- `dataset_type: synthetic | manifest`
Choix du mode de chargement.

- `manifest_root`
Racine utilisee pour resoudre les manifests relatifs.

- `train_manifest`, `val_manifest`, `test_manifest`, `ood_manifest`
Noms ou chemins des manifests en mode `manifest`.

- `train_samples`, `val_samples`, `test_samples`, `ood_samples`
Tailles utilisees seulement en mode `synthetic`.

## experiments

- `names`
Liste ordonnee des modeles a entrainer.

Valeurs supportees actuellement:
- `softmax`
- `mc_dropout`
- `deep_ensemble`
- `edl`
- `bnn`
- `hybrid`

- `mc_passes`
Nombre de passes MC pour `mc_dropout`, `bnn`, `hybrid`.

- `ensemble_size`
Nombre de membres pour `deep_ensemble`.

- `output_dir`
Repertoire de sortie des rapports/figures.

- `checkpoint_dir`
Repertoire de checkpoints (`*.pt`).

## Exemple profile rapide (debug)

```yaml
training:
  epochs: 2
  batch_size: 16
  lr: 0.001
  beta_max: 0.0005
  beta_warmup_epochs: 1
  phase1_epochs: 1
  early_stopping_patience: 1
  early_stopping_min_delta: 0.0

experiments:
  names: ["softmax", "edl", "hybrid"]
  mc_passes: 5
  ensemble_size: 2
```

## Exemple profile plus robuste (reel)

```yaml
data:
  dataset_type: "manifest"
  manifest_root: "data"
  train_manifest: "train_manifest.csv"
  val_manifest: "val_manifest.csv"
  test_manifest: "test_manifest.csv"
  ood_manifest: "ood_manifest.csv"

training:
  epochs: 30
  batch_size: 64
  lr: 0.0005
  beta_max: 0.001
  beta_warmup_epochs: 10
  phase1_epochs: 3
  early_stopping_patience: 6
  early_stopping_min_delta: 0.0005

experiments:
  names: ["softmax", "mc_dropout", "deep_ensemble", "edl", "bnn", "hybrid"]
  mc_passes: 30
  ensemble_size: 5
```

## Bonnes pratiques

- Garder `num_classes` coherent avec les labels.
- Verifier que `input_length` correspond a la fenetre clinique cible.
- En mode `manifest`, tester d'abord sur un subset.
- Augmenter `mc_passes` seulement quand la pipeline est stable.
- Stocker les sorties par run si tu veux comparer plusieurs configs.
