# Rédaction de la thèse — tableau de bord

**Titre** — *Analyse des signaux ECG par intelligence artificielle pour la fiabilité clinique : modélisation de l'incertitude et prise en compte des variations induites par les comorbidités MCV–MNT*
**Sous-titre** — *Quand la décomposition de l'incertitude est-elle fiable, et que peut-on garantir en son absence ?*
**Classe** — `yathesis` (classe française de référence pour les thèses), migrée le 25/09/2026
**Compilation** — `cd thesis && latexmk -pdf main.tex` (⚠ ~7 min en compilation froide)
**Plan de référence** — [`plan/PlanTheseECG_ISy_v6.pdf`](plan/PlanTheseECG_ISy_v6.pdf) (version 6, 23/09/2026)
**Alignement** — titre, titres de chapitres et découpage conformes au plan v6 (25/09/2026)

---

## Gabarit LaTeX

Le manuscrit est passé de la classe `book` nue à **`yathesis`** le 25/09/2026, l'école doctorale
n'imposant pas de modèle. `yathesis` apporte la page de couverture normalisée, la page de mots
clés, la page laboratoire, les résumés bilingues, le sommaire + table des matières détaillée,
les listes de tableaux et figures, et la 4ᵉ de couverture.

| Fichier | Rôle |
|---|---|
| `main.tex` | squelette : packages, structure en 3 parties, inclusion des chapitres |
| `configuration/characteristics.tex` | **toutes les métadonnées** (titre, auteur, jury, école doctorale, dates) |
| `configuration/macros.tex` | notations (`\Uep`, `\Ual`, `\Dir`, `\KL`…), environnements de théorèmes, réglages de composition |
| `configuration/thesis.cfg` | bibliographie (importé automatiquement par la classe) |
| `liminaires/resumes.tex` | résumé français + abstract anglais (≤ 1700 caractères chacun) |
| `liminaires/remerciements.tex` | à rédiger en fin de parcours |
| `main_book.tex` | **repli** : version antérieure sur la classe `book`, conservée compilable |

### Couverture — état au 26/09/2026

Renseigné et vérifié : **logo EPT** (récupéré sur `ept.edu.sn`), **École Doctorale Polytechnique
de Thiès (EDPT)** (arrêté N°00000144 MESRI/EPT/DIR, source
[ept.edu.sn/ecole-doctorale-edpt](https://ept.edu.sn/ecole-doctorale-edpt/)), discipline
**Ingénierie mathématiques et systèmes intelligents**. L'**ISI Dakar a été retiré** de la
couverture : il n'y figurait que via `\coinstitute`, qui déclare une *cotutelle formelle* et
allongeait la mention « docteur de … et de … ».

> ⚠️ **Reste « À CONFIRMER » dans `characteristics.tex`** : **date de soutenance** (placeholder
> 01/12/2027), **composition du jury**, répartition **directeur / co-encadrant** (déduite de
> l'ordre des signatures des articles, non documentée), et la **spécialité** — l'EDPT en liste
> trois dans cette formation doctorale (*Mathématiques appliquées*, *Informatique & Télécoms*,
> *Systèmes Intelligents*) ; « Systèmes intelligents » a été retenu. Vérifier aussi que l'usage
> du logo sur une couverture de thèse est admis par l'établissement.

**Les encadrants apparaissent deux fois** — sous « Thèse dirigée par » puis dans « Composition du
jury ». **Ce n'est pas un bug** : c'est la convention des couvertures de thèses françaises, et le
specimen officiel de `yathesis` fait de même. Cela saute aux yeux uniquement parce que le jury
n'est pas encore renseigné, donc le second bloc ne contient que ces deux mêmes noms. Le problème
disparaît dès que `\referee`, `\committeepresident` et `\examiner` sont remplis.

**Le débordement de 17,6 pt vient de la classe, pas du manuscrit.** Vérifié sur un document
minimal : la valeur reste *exactement* 17,62482 pt avec un titre long comme avec un titre court,
et n'a bougé sous aucune de mes modifications (retrait de l'ISI, logo, école doctorale,
spécialité). C'est un élément de largeur fixe de la maquette de couverture `yathesis`. Rien à
corriger.

---

## Figures

`figures/` contient **15 figures**, toutes issues de vos propres articles — aucune reprise du web
(droits et plagiat). Chaque légende porte la mention « Figure reprise de l'Article *n* ».

| Chapitre | Figures | Source |
|---|---|---|
| 1 | chaîne d'interprétation ECG, frise de l'évolution des modèles | Art. 1 (extraites du PDF du survey) |
| 2 | vue d'ensemble du protocole, 3 diagrammes de fiabilité, 2 ROC hors distribution | Art. 2 (`camera_ready/figures/`) |
| 3 | plafond de preuve (ECE 0,175 → 0,025), confusion dérivation MLII/V5 | Art. 3 (`revision2/figures/` = **split par sujet**) |
| 4 | matrice de réponse, diaphonie, amplitude des trois canaux | Art. 6 (`en/figures/`) |
| 5 | conforme sur sortie évidentielle, anatomie de la garantie, prix de la réparation, échangeabilité, loi de budget | Art. 5 et 7 |

Les chapitres 6 et 7 n'ont pas de figure : ils n'ont pas encore de contenu. Pour toute figure
manquante, le dépôt contient **346 tracés** dans `outputs/` regénérables depuis les données — c'est
la source à privilégier plutôt qu'une image trouvée en ligne.

**État vérifié — 26/09/2026** : 105 p., 15 figures, 0 référence non résolue, 2 boîtes sous-remplies,
1 débordement imputable à la classe (voir ci-dessus). Structure en 3 parties : *Le socle* (ch. 1–3),
*Le cœur* (ch. 4–6), *Bilan* (ch. 7).

Dépendances installées par `tlmgr` lors de la migration : `yathesis`, `morewrites`, `oberdiek`,
`colophon`, `epigraph`, `etoc`, `fncychap`, `nonumonpart`, `draftwatermark`, `datatool`,
`adjustbox`, `marvosym`, `xifthen`, `xpatch`, `hypcap`, `ifmtarg`, `nextpage`.

---

## Correspondance chapitre ↔ article ↔ source

| Chap. | Fichier | Article | État | Rédigé | Où est la matière première |
|---|---|---|---|---|---|
| 1 | `ch1_cadre.tex` | **Art. 1** — Survey UQ ECG | ✅ Accepté — sous presse (Springer LNNS 2118, ch. 27) | ✅ **v2 — 25/09/2026** (14 p., alignée v6) | `papers/paper_0/` |
| 2 | `ch2_modele_hybride.tex` | **Art. 2** — Modèle hybride | ✅ Accepté (CARI 2026) | ✅ **v1 — 25/09/2026** (8 p.) | `papers/02_cari2026_hybrid/camera_ready/` |
| 3 | `ch3_benchmark.tex` | **Art. 3** InceptionTime-EDL<br>**Art. 4** Benchmark unifié | ✅ Accepté<br>📝 Manuscrit rédigé, **grille à faire tourner (GPU)** | 🟠 **v1 — 25/09/2026** (6 p.) : §3.4 réelle, grille vide | `papers/03_cnria2026_inceptiontime_edl/`<br>`papers/05_benchmark_unified/` (fusionne `paper2_resnet_hybrid` + `paper3_transformer_edl`) |
| **4** | `ch4_identifiabilite.tex` | **Art. 6** — Identifiabilité | 📝 **Prêt à soumettre, lieu à arrêter** | ✅ **v1 — 25/09/2026** (8 p.) | `papers/06_identifiability/` |
| **5** | `ch5_garanties.tex` | **Art. 5** Conformal<br>**Art. 7** Couverture par groupe | ✅ Accepté (INTELSYST, Best Paper nommé)<br>📝 Prêt à soumettre | 🟠 **v1 — 25/09/2026** (6 p.) : §5.1–5.5 réelles, §5.6 et §5.9 vides | `papers/04_intelsyst2026_conformal/`<br>`papers/paper5_conformal_journal/` |
| **6** | `ch6_conflit_modalites.tex` | **Art. 8** — Conflit de modalités | 🔵 À produire | ⬜ plan seul | *(rien encore)* |
| 7 | `ch7_synthese.tex` | — | 🔵 À produire | ⬜ plan seul | — |

**Règle de rédaction :** les chapitres 1, 2, 3 et une partie du 5 se rédigent par *refonte* d'articles existants (traduction, harmonisation des notations, ajout des transitions). Les chapitres 4, 6 et la partie neuve du 5 se rédigent **après** la recherche, pas avant.

---

## Ordre de travail recommandé

| Priorité | Action | Pourquoi |
|---|---|---|
| **1** | Intégrer PTB-XL au pipeline | Conditionne les chapitres 3, 4, 5, 6 |
| **2** | Déposer l'accréditation PhysioNet (formation CITI) | Seul délai administratif ; bloque les chapitres 5 et 6 |
| **3** | Soumettre les 2 articles rédigés | Capital mort → acquis, sans coût de recherche |
| **4** | Chapitre 4 (identifiabilité) | **Jalon non négociable : soumission avant fin sept. 2027** |
| **5** | Chapitre 5, puis 6 | Dans cet ordre : le 6 dépend du critère du 4 |

**Rédaction du manuscrit :** ne pas attendre la fin. Les chapitres 1–3 sont rédigeables **dès maintenant** à partir des articles acceptés — c'est du temps gagné pendant que les calculs tournent.

---

## Conventions

- **Notations** — définies une seule fois dans `main.tex` (`\Uep`, `\Ual`, `\Ucf`, `\Dir`, `\KL`). Ne pas les redéfinir par chapitre : c'est la première cause d'incohérence entre chapitres issus d'articles différents.
- **Figures** — dans `figures/`, `\graphicspath` est déjà réglé. Reprendre les sources depuis `outputs/` et `papers/*/figures/` plutôt que de recompiler.
- **Bibliographie** — `bib/references.bib` (copie de `references_ecg_uncertainty.bib` à la racine). ⚠️ Les deux fichiers vont diverger : décider lequel fait foi, et ne mettre à jour que celui-là.
- **En-têtes de chapitre** — chaque `.tex` commence par un bloc de commentaires indiquant son état, sa source et ses dépendances. Le tenir à jour : c'est ce qui rend le dossier navigable dans six mois.

---

## Points de vigilance inscrits dans les chapitres

- `ch2` — **Écart au plan v6.** Le plan annonce un « encodeur convolutif » ; l'Art. 2 utilise en réalité une dorsale **MLP** (500→256→256), choix délibéré pour neutraliser le facteur architectural. Le ch. 2 écrit la réalité du code ; le plan est à corriger sur ce point.
- `ch2` — **Découpage disjoint par enregistrement (29 / 8 / 11), pas par sujet.** Les enregistrements **201 et 202 sont le même patient** (202 en validation, 201 en test dans `data/mitdb/*_manifest.csv`). L'entraînement n'est pas contaminé, mais la sélection de modèle l'est. Écrit explicitement au ch. 2 §2.4.1, corrigé et chiffré au ch. 3 §3.4.1. **Ne pas qualifier le protocole de l'Art. 2 d'« inter-patients » sans réserve.**
- `ch3` — **§3.4 (Art. 3) = chiffres réels. §3.2, §3.3, §3.5 = tableaux vides annoncés comme vides.** Aucun chiffre inventé. Le tableau 3.3 donne l'état de la grille.
- `ch3` — **Ordonnancement impératif** : instrumenter le coût (O4) **avant** de lancer la grille — les poids sont supprimés cellule par cellule, une mesure oubliée coûte 400 réentraînements.
- `ch3` — **Le protocole OOD par classe exclue est biaisé** : sur plusieurs enregistrements OOD, le canal 0 est V5 et non MLII. En restreignant à dérivation identique, l'AUROC passe de 0,822 à 0,908. Le protocole du ch. 2 **sous-estime** donc la détection de nouveauté de classe.
- `ch3` — **PTB-XL n'est pas intégré.** Toute affirmation de généralisation est suspendue à ce chantier.
- `ch4` — **Antériorité levée** (22/09/2026). Le préprint 2026 sur la *calibration épistémique* des classifieurs du second ordre porte sur la **justesse** de la quantité annoncée, une distribution du second ordre étant donnée ; le ch. 4 porte sur l'**attribution** entre deux canaux concurrents. Critères orthogonaux : le premier est cité comme acquis, le second est revendiqué. Positionnement déjà rédigé au ch. 1, §1.3.4.
- `ch4` — **κ = 4,85 passe le seuil de 5.** C'est le critère de **sélectivité** (0,577 < 0,6), pas le scalaire, qui prononce le rejet. Un diagnostic réduit à κ aurait conclu à tort — à ne pas simplifier en relecture.
- `ch4` — **L'enchevêtrement des canaux n'est pas la contrainte active** (ρ de −0,42 à +0,13, seuil 0,9). Le problème n'est pas que les deux canaux soient redondants, c'est que l'un est vide. Un remède décorrélant traiterait la mauvaise défaillance.
- `ch4` — **Repli activé.** La dérivation formelle n'est pas faite : le manuscrit adopte la Proposition 1 comme *définition opérationnelle* et livre une caractérisation empirique, annoncée comme telle. La preuve de suffisance reste la question théorique ouverte.
- `ch4` — **Résultat acquis** (`papers/06_identifiability/`) : les 5 hybrides MIT-BIH publiés échouent le diagnostic, par effondrement du postérieur (graines 42/43/45) ou retour au prior (44). L'échec est invisible à l'accuracy, l'ECE et l'OOD-AUROC.
- `ch6` — **Chapitre le plus risqué**, placé en dernier. Si le calendrier dérape, c'est celui qui saute ; la thèse reste défendable sur les chapitres 4 et 5.
- `ch5` — ⚠️ **L'hypothèse centrale de la thèse n'est PAS confirmée par les données actuelles.** Le Mondrian **par groupe** ne répare rien (0,266 → 0,275) ; c'est le Mondrian **par classe** qui répare (0,948). La défaillance est alignée sur la rareté de la classe, pas sur les strates patients. Ni infirmée (proxy grossier, 2 à 15 patients/strate) — à retester sur MIMIC-IV. **Point le plus sensible du manuscrit : à préparer pour le comité.**
- `ch5` — **R2 non implémenté.** Le protocole d'artéfacts (*MIT-BIH Noise Stress Test*) est annoncé au ch. 1 §1.1.3 et attendu au ch. 5. Tant qu'il n'est pas fait, le ch. 1 promet quelque chose que le ch. 5 ne tient pas.
- `ch5` — **Accréditation PhysioNet toujours non déposée.** L'Art. 7 est validé sur MIT-BIH avec un proxy thérapeutique documenté ; les strates CIM-10 restent suspendues.
- `ch7` — Les **cinq** limites assumées y sont listées (la (v), interface sans validation utilisateur, vient du plan v6). Ne pas les diluer en fin de rédaction.

---

## Suivi des recommandations du comité (11/02/2026)

Le manuscrit suit la numérotation du plan v6. Table de correspondance imprimée au ch. 1 (tab. 1.4).

| Code | Objet | Où | État |
|---|---|---|---|
| O1 | Redondance bayésien/évidentiel | ch. 4 | ✅ Traité — devenu contribution |
| O2 | Modèle « trop prudent » sur les comorbides | ch. 5 | 🟠 En cours — plancher d'utilité, 1re valeur mesurée |
| O3 | Données multi-centriques, *dataset shift* | ch. 3, 5 | 🔴 Non traité — verrou n°1 |
| O4 | Coût computationnel | ch. 3 | 🟠 En cours — à instrumenter avant la grille |
| R1 | État de l'art et erreurs de prédiction | ch. 1 | ✅ Traité |
| R2 | Sources d'erreurs de mesure | ch. 1 §1.1.3 (analyse), ch. 5 (protocole) | 🟠 Analyse rédigée, protocole non implémenté |
| R3 | Interface d'interprétation clinicien | ch. 5, 7 | 🔴 À venir |

---

## Arborescence

```
thesis/
├── main.tex              squelette, notations, packages
├── frontmatter/          résumé / abstract
├── chapters/             un fichier par chapitre
├── figures/              figures du manuscrit
├── bib/references.bib    bibliographie
└── plan/                 plans et états des lieux (PDF + sources)
```
