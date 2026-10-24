# Article 7 — Couverture conforme conditionnelle (groupe, classe, patient)

**Rôle dans la thèse** : chapitre 5, article marqué *priorité 1* dans
`thesis/plan/PlanTheseECG_ISy_v6.tex` (objectif déclaré MCV–MNT). Le plan prévoit
que la méthode soit « développée et validée sur MIT-BIH **avant** l'obtention des
données de comorbidité » — c'est exactement ce que fait ce manuscrit.

Manuscrit : `en/article_group_conditional_ieee.tex` (IEEEtran conference, 7 p.).

## Ce que l'article établit (résultats réels, α = 0,05)

| Constat | Chiffre |
|---|---|
| Couverture marginale (tête EDL, split officiel) | 0,985 ± 0,004 |
| Couverture de la classe S sous le même seuil | **0,266 ± 0,198** |
| Pire patient (record 107) | 0,834, report 74 % |
| Mondrian par classe : pire classe réparée | 0,948 ± 0,003 |
| … prix payé : taux de report | 0,111 → **0,896** |
| Mondrian par groupe (comorbidité proxy) | n'change rien (0,968 → 0,968) |
| Calibration partagée vs disjointe (même population d'évaluation) | classe S 0,962 → **0,711 ± 0,256** |
| … alors que la couverture marginale bouge de | 0,971 → 0,966 |
| Ajouter des battements ne répare pas | plateau 0,760 à 10 patients |

Les groupes patients viennent des en-têtes MIT-BIH (âge, sexe, **traitement
médicamenteux**) : la charge thérapeutique sert de proxy documenté de la
comorbidité, en attendant les strates CIM-10 de MIMIC-IV-ECG. La définition des
groupes est isolée dans `scripts/build_patient_groups.py` — c'est le seul fichier
à changer le jour où les données de comorbidité arrivent.

## Reproduire (CPU, ~40 min)

```bash
python scripts/build_patient_groups.py        # en-têtes .hea -> strates patients
python scripts/cache_probs_article7.py        # 10 modèles x 37 809 segments -> .npz
python scripts/run_group_conformal.py --draws 200   # expériences A..E
python scripts/make_article7_figures.py       # figures + tables LaTeX
cd papers/07_group_conditional/en && pdflatex ... bibtex ... pdflatex x2
```

Les modèles sont les 10 points de contrôle déjà entraînés de `conformal/`
(article 5) : **aucun réentraînement**, tout tourne sur CPU depuis le cache de
probabilités. Aucun chiffre du manuscrit n'est saisi à la main : les tables sont
générées dans `en/tables/` par `make_article7_figures.py`.

## Expériences

| Exp. | Question | Sortie |
|---|---|---|
| A | Que cache la garantie marginale sur le split officiel ? | `outputs/article7/expA_official_split.csv` |
| B | Split par battement vs par patient (variance de la couverture) | `expB_exchangeability.csv` |
| C | 4 taxonomies × 4 schémas de groupe, 200 splits patients stratifiés | `expC_conditioning.csv` |
| D | Loi de budget : m patients de calibration, test fixe | `expD_sample_size.csv` |
| E | Même population d'évaluation, calibrants partagés vs disjoints | `expE_shared_patients.csv` |

Le cœur méthodologique est `src/uq/group_conformal.py` (APS/RAPS vectorisé,
seuils Mondrian par groupe / par classe / croisés, plancher fini
n ≥ ⌈1/α⌉−1, tirages au niveau patient). `check_agreement()` vérifie que le
score reproduit celui de `src/models/conformal.py` utilisé par l'article 5.

## Points ouverts avant soumission

- **Venue à choisir** ; 7 pages actuellement (à ramener à 6 si la limite l'exige :
  la section V-B et la table IV sont les plus compressibles).
- Le proxy médicamenteux doit être présenté comme tel dans toute discussion orale ;
  ne pas laisser entendre que la comorbidité CIM-10 a été testée.
- La citation `sy2026conformal` (article 5) est en « under review » : mettre à jour
  la référence dès que le statut change.
