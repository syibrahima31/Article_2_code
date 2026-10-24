# Article 4 — Benchmark unifié (dorsales × têtes d'incertitude)

Fusionne et remplace deux brouillons antérieurs :
`papers/paper2_resnet_hybrid/` (ResNet hybride) et
`papers/paper3_transformer_edl/` (*Convolution, Attention, or Both?*).
La fusion est délibérée : séparés, ils exposent à un reproche de saucissonnage ;
ensemble, ils forment une seule étude croisée 8 × 6.

## État

| Élément | État |
|---|---|
| Manuscrit `en/article_benchmark_unified_ieee.tex` | ✅ Compile (4 p., 0 référence non résolue) |
| Infrastructure de grille | ✅ Testée de bout en bout |
| **Résultats de la grille** | ❌ **Aucun** — la grille n'a pas encore tourné |

Tous les `\TBD` du manuscrit correspondent à des chiffres qui n'existent pas
encore. **Aucun résultat n'est inventé.**

## Pourquoi la grille n'a pas tourné en local

240 cellules × jusqu'à 90 époques sur 71 735 segments, dont `deep_ensemble`
qui coûte 5 entraînements par cellule → **400 entraînements**. Mesuré sur cette
machine (M-series, 8 cœurs) : ~65 s pour 2 époques d'InceptionTime sur
512 échantillons, soit de l'ordre de 2 h/époque sur le jeu complet. Il faut un GPU.

## Lancer la grille

```bash
bash scripts/prepare_benchmark_upload.sh     # crée ThesisBenchmark_colab.zip (144 Mo)
# → upload sur Google Drive
# → ouvrir notebooks/colab_benchmark_unified.ipynb (runtime GPU)
```

Puis, dans le notebook (ou en local avec `--device cuda`) :

```bash
python -m scripts.run_benchmark_grid --device cuda --no-keep-checkpoints
```

Propriétés utiles :

- **Reprise** : chaque cellule écrit son `metrics.json` et est sautée au
  relancement. Une déconnexion Colab ne coûte que la cellule en cours.
- **Découpage** : `--shard 1/4` … `--shard 4/4` pour quatre sessions parallèles.
- **Budget** : `--limit N` s'arrête après N cellules.
- **Sous-grille** : `--backbones`, `--methods`, `--seeds`.
- `predictions.npz` est conservé par cellule : toute métrique ultérieure
  (conforme, identifiabilité) se recalcule sans réentraîner.

## Récupérer les tables

```bash
python -m scripts.summarize_benchmark_grid \
    --root outputs/benchmark_unified \
    --out  papers/05_benchmark_unified/en/tables
```

Le manuscrit fait `\input{tables/table_main.tex}` : les chiffres entrent sans
toucher au `.tex`. `coverage.csv` indique les cellules manquantes, donc une
grille partielle reste exploitable.

## À faire avant soumission

1. Faire tourner la grille, régénérer les tables.
2. Rédiger les sections `\TBD` (§V-A stabilité des classements, §V-B, §V-C
   attribution de variance, §V-D coût, §VI discussion, §VII conclusion).
3. Ne pas affaiblir la limite PTB-XL : elle n'est pas intégrée, aucune
   affirmation de généralisation n'est permise.
