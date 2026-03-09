# Data And Manifests

Ce document decrit la couche donnees du projet.

## 1. Modes de donnees supportes

Le pipeline supporte deux modes via `data.dataset_type`.

- `synthetic`
Genere des signaux ECG-like synthetiques pour bootstrap de pipeline.

- `manifest`
Charge de vrais signaux depuis des fichiers listes dans des manifests CSV.

Implementation: `src/data_pipeline.py`.

## 2. Mode synthetic

Datasets:
- `SyntheticECGDataset`
- `SyntheticOODDataset`

Caracteristiques:
- Signaux normalises z-score.
- Dataset OOD genere avec dynamique plus agressive et bruit plus fort.
- Rapide pour valider flux training/evaluation sans dependre des donnees cliniques.

## 3. Mode manifest

Dataset: `ManifestECGDataset`.

Colonnes requises dans chaque manifest:
- `signal_path`
- `label`

Formats de signaux supportes:
- `.npy`
- `.csv`
- `.txt`

Traitement applique a chaque signal:
1. Chargement du signal.
2. Mise a longueur `input_length` via interpolation lineaire.
3. Normalisation z-score.
4. Conversion `torch.float32`.

## 4. Resolution des chemins

`manifest_root` et les noms de manifests sont resolus dans `src/data_pipeline.py`.

Regles:
- Manifest absolu: utilise tel quel.
- Manifest relatif: prefixe par `manifest_root`.
- `signal_path` dans un manifest:
si relatif, resolu relativement au dossier du manifest.

## 5. Generer les manifests

Script: `src/data/prepare_manifests.py`.

Input attendu: `metadata.csv` avec:
- `signal_path` (obligatoire)
- `label` (obligatoire)
- `patient_id` (optionnel)
- `is_ood` (optionnel)

Commande type:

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

Sorties:
- `data/train_manifest.csv`
- `data/val_manifest.csv`
- `data/test_manifest.csv`
- `data/ood_manifest.csv`

## 6. Split patient-aware

Si `patient_id` existe:
- Les echantillons d'un patient restent dans un seul split.
- En mode par defaut, le split est stratifie par label au niveau groupe patient.

Options:
- `--stratified-group-split` (defaut)
- `--no-stratified-group-split`

Si `patient_id` absent:
- Split aleatoire standard par echantillon.

## 7. Gestion OOD dans le script de split

Cas 1: `is_ood` present dans metadata
- `is_ood=true` -> OOD
- `is_ood=false` -> ID (train/val/test)

Cas 2: `is_ood` absent
- Si `--ood-ratio > 0`, extraction aleatoire d'une part OOD.
- Sinon OOD vide.

## 8. Checklist qualite data (avant entrainement)

- Verifier absence de fuite patient entre train/val/test.
- Verifier distribution des labels par split.
- Verifier couverture clinique minimale par classe.
- Verifier longueur/re-echantillonnage des signaux.
- Verifier bruit et artefacts extremement courts/longs.
- Verifier que `label` est un entier dans `[0, num_classes-1]`.

## 9. Exemple de metadata

Template disponible: `data/templates/metadata_template.csv`.

## 10. Points d'extension

- Ajouter filtrage physiologique (bandpass, baseline wander removal).
- Ajouter segmentation par battement.
- Ajouter normalisation specifique par patient/lead si necessaire.
- Ajouter verification automatique de split patient dans un rapport JSON.

## 11. Pipeline MITDB pre-integre

Script dedie:
- `src/data/prepare_mitdb.py`

Ce script:
- telecharge MITDB via WFDB si necessaire
- extrait des segments battement-centres
- applique un mapping symboles -> classes AAMI
- genere metadata + manifests directement exploitables

Voir:
- `docs/08_MITDB_GUIDE.md`
