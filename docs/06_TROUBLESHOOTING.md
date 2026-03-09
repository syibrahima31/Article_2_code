# Troubleshooting

Ce guide couvre les problemes frequents observes pendant le developpement et l'execution.

## 1. Installation et environnement

### Symptome

`pip` n'installe rien, erreurs de connexion PyPI.

### Cause probable

Pas d'acces internet depuis la machine/session.

### Action

- Methode standard: `pip install -r requirements.txt`
- Methode offline: `scripts/build_wheelhouse.sh` puis `scripts/install_offline.sh`

## 2. Erreur OpenMP / libomp

### Symptome

- `OMP Error #179 Can't open SHM2`
- `OMP Error #15 libomp already initialized`

### Action

- Essayer execution hors sandbox si possible.
- Tester variables env:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python -m src.main
```

Si conflit persistant:
- Verifier que Torch/NumPy/BLAS proviennent d'une stack coherente.
- Eviter melange de plusieurs runtimes OpenMP.

## 3. Erreur numpy trapz/trapezoid

### Symptome

`AttributeError: module 'numpy' has no attribute 'trapz'`

### Etat actuel

Deja corrige dans `src/uq/metrics.py`.
Implementation utilise `np.trapezoid` avec fallback `np.trapz`.

## 4. Manifests introuvables

### Symptome

`FileNotFoundError: Manifest not found`

### Verification

- `data.dataset_type` doit etre `manifest`.
- `data.manifest_root` correct.
- Fichiers manifests presents.

### Test rapide

```bash
ls -la data/train_manifest.csv data/val_manifest.csv data/test_manifest.csv data/ood_manifest.csv
```

## 5. Colonnes metadata/manifests invalides

### Symptome

- `Missing columns in metadata`
- `Missing columns in manifest`

### Action

Verifier colonnes:
- metadata: `signal_path`, `label` obligatoires
- manifest: `signal_path`, `label`

## 6. Extension de signal non supportee

### Symptome

`Unsupported signal extension`

### Action

Formats supportes actuellement:
- `.npy`
- `.csv`
- `.txt`

Convertir les autres formats en `.npy` avant generation des manifests.

## 7. Mismatch classes / labels

### Symptome

- Loss instable
- Metriques incoherentes

### Verification

- `model.num_classes` doit couvrir tous les labels.
- Labels doivent etre des entiers non negatifs.

## 8. Early stopping trop agressif

### Symptome

Arret precoce apres peu d'epoques.

### Action

Ajuster dans `configs/default.yaml`:
- augmenter `early_stopping_patience`
- reduire `early_stopping_min_delta`
- augmenter `epochs`

## 9. OOD metrics NaN

### Symptome

`ood_auroc` ou `tnr_at_tpr95` NaN.

### Cause

Insuffisance de variabilite scores ou classes attendues absentes.

### Action

- Verifier que `ood_manifest` contient vraiment des donnees OOD.
- Verifier que test ID et OOD ne sont pas identiques.

## 10. Figures manquantes

### Symptome

Pas de PNG apres run.

### Action

- Verifier permissions ecriture `outputs/`.
- Verifier plantage avant etape export.
- Verifier erreurs Python silencieuses dans logs.

## 11. Performance lente

### Causes frequentes

- `mc_passes` trop eleve.
- `ensemble_size` eleve.
- Device CPU.

### Action

- Reduire `mc_passes` en debug.
- Reduire `ensemble_size`.
- Limiter la liste `experiments.names` temporairement.

## 12. Commandes diagnostic rapide

Compiler tout:

```bash
python -m compileall src
```

Verifier package:

```bash
python -c "import torch,numpy,pandas,sklearn,matplotlib,yaml; print('ok')"
```

Verifier config charge:

```bash
python -c "from src.utils.config import load_config; print(load_config('configs/default.yaml'))"
```

## 13. Procedure de reprise apres echec

1. Sauvegarder la stack trace complete.
2. Verifier environnement (`.venv`, imports).
3. Verifier config (`configs/default.yaml`).
4. Relancer en mode `synthetic` minimal.
5. Repasser en `manifest` apres validation.
