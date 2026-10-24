# Article 6 — Identifiabilité de la décomposition épistémique/aléatoire

Chapitre 4 de la thèse. Jalon annoncé comme non négociable
(`thesis/README.md` : soumission avant fin sept. 2027).

## État

| Élément | État |
|---|---|
| Manuscrit `en/article_identifiability_ieee.tex` | ✅ Compile (5 p., 0 référence non résolue) |
| Décomposition à trois voies | ✅ `src/uq/decomposition.py` |
| Générateur synthétique contrôlé | ✅ `src/uq/synthetic_uq.py` |
| Diagnostic exécutable | ✅ `src/uq/identifiability.py` |
| Sweep interventionnel (75 modèles) | ✅ **Résultats réels** |
| Diagnostic rétrospectif (5 checkpoints) | ✅ **Résultats réels** |
| Figures | ✅ 3 PDF |

**Tous les chiffres du manuscrit sont réels et reproductibles.**

## L'argument

Un modèle hybride bayésien-évidentiel possède **deux** canaux épistémiques —
dispersion du postérieur des poids, et vacuité évidentielle — pour une seule
entropie prédictive observable. La décomposition n'est donc pas déterminée par
la distribution prédictive. On rend l'identifiabilité opérationnelle comme la
*réponse de chaque canal à des interventions* qui déplacent une incertitude à la fois.

## Résultats obtenus

**Interventionnel** (5 × 5 niveaux × 3 graines = 75 modèles, aléatoire connue
en forme close) :

| Canal | ∂/∂e | ∂/∂a | R² |
|---|---|---|---|
| U_ep (poids) | −0,0016 | −0,0004 | 0,35 |
| U_dist (vacuité) | 0,0763 | 0,0444 | 0,75 |
| U_al (modèle) | **0,3066** | 0,4190 | 0,77 |
| H[p(y\|x)] (vérité) | 0,0010 | 1,2871 | 0,97 |

La vérité terrain est parfaitement séparable (sélectivité 0,999) ; le modèle ne
l'est pas (0,577) : **42 % de sa réponse « aléatoire » est causée par
l'intervention épistémique**. Le canal des poids est inerte, et de signe erroné.
κ = 4,85 contre 1,75 pour la référence.

**Rétrospectif** (5 hybrides MIT-BIH publiés, graines 42–46) : les 5 sont
rejetés, par deux mécanismes distincts — postérieur effondré en masse ponctuelle
(σ_q/σ_p = 0,028, graines 42/43/45) ou ramené au prior (0,918, graine 44).
Le coefficient de variation de σ_q ne dépasse jamais 0,016 : le postérieur
n'a qu'un degré de liberté effectif. L'« incertitude épistémique » rapportée
porte entre 0,03 % et 2,8 % de l'entropie prédictive.

Point important : ces modèles ne sont pas défaillants. Leurs métriques de
classification et de calibration sont celles publiées. La défaillance est
invisible à l'accuracy, au macro-F1, à l'ECE et à l'OOD-AUROC — d'où le besoin
d'un diagnostic dédié.

## Reproduire

```bash
python -m scripts.run_identifiability sweep \
    --levels 0 0.25 0.5 0.75 1.0 --seeds 42 43 44 --epochs 40    # ~40 min CPU
python -m scripts.run_identifiability retro                       # ~5 min CPU
python -m scripts.make_identifiability_figures
```

`sweep --analyze-only` refait l'analyse depuis `sweep_runs.csv` sans réentraîner.

## À traiter avant soumission

1. **Antériorité.** `thesis/README.md` signale un preprint 2026 sur
   l'identifiabilité des classifieurs du second ordre (arXiv 2606.10777,
   à vérifier). Il **n'est pas cité** faute d'avoir pu être vérifié.
   Le vérifier, le lire, positionner §II.
2. **Proposition 1** est adoptée comme définition opérationnelle, pas démontrée.
   C'est le repli documenté (caractérisation empirique, annoncée comme telle).
   La preuve de suffisance reste la question théorique ouverte.
3. **PTB-XL** : le volet rétrospectif ne couvre qu'un jeu de données.
