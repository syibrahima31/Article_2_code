# État des lieux — Thèse ECG / Quantification d'incertitude
Date : 20 juillet 2026 · Référence : `PerspectiveTheseISy.pdf` (5 perspectives)

---

## 1. Vue d'ensemble

| Perspective | Intitulé | Avancement | Verrou principal |
|---|---|---|---|
| P1 | Fondements théoriques + entraînement stable (Rényi/ELBO_α) | **~25 %** — implémentation empirique OK, théorie absente | Aucune α-divergence codée ; pas de PTB-XL |
| P2 | UQ + calibration + interactions MCV–MNT (diabète, cancer) | **~5 %** — outillage calibration existe, volet clinique nul | Pas de données comorbidités ; pas de cohorte |
| P3 | Robustesse OOD + suivi longitudinal | **~35 %** — OOD opérationnel, longitudinal inexistant | Pas de modèle temporel (LSTM bayésien) |
| P4 | Interprétabilité + validation clinique | **~0 %** | Aucune attribution, aucun dashboard, aucun panel |
| P5 | Multimodal Transformer + télémédecine | **~10 %** — backbone Transformer ECG seul | Aucune branche texte, pas de fusion |

**Lecture globale :** le socle *empirique* (pipeline, backbones, EDL, bayésien, conformal, MIT-BIH) est solide et a déjà produit 7 articles dont **2 acceptés** (survey ICICT 2026, modèle hybride CARI 2026). Le socle *théorique* (P1) et tout le versant *clinique/humain* (P2, P4) restent à construire. C'est le déséquilibre principal à corriger.

**Positionnement du Paper 0 (survey).** Le survey ICICT 2026 constitue le *socle bibliographique* de la thèse : il cartographie les familles méthodologiques (inférence variationnelle, MC-dropout, ensembles, EDL/Dirichlet, logique subjective), les métriques d'incertitude, les bases de données, et identifie explicitement comme verrous ouverts le coût computationnel, le passage à l'échelle et **l'absence de standards unifiés de calibration**. Ces verrous sont précisément ceux que P1 (fondements) et P2 (calibration) prétendent lever : le survey fournit donc la *justification externe* du plan de thèse. Il couvre aussi le chapitre « État de l'art » du manuscrit — chantier de rédaction déjà réglé.

---

## 2. Ce qui est réellement fait

### 2.1 Code (`src/`)
- **Pipeline complet** : `data_pipeline.py`, préparation MIT-BIH (`src/data/prepare_mitdb.py`), manifests, split patient-aware.
- **Backbones (8)** : SimpleCNN, ResNet1D, xResNet, MSResNet, ConvNeXt, InceptionTime (+ version « strict »), Transformer.
- **Têtes UQ** : `edl_head.py` (Dirichlet évidentiel), `bayesian_layers.py` (Bayes-by-Backprop, KL gaussien), `hybrid_model.py` (hybride bayésien-évidentiel), `transformer_edl.py`, `conformal.py` (APS/RAPS, couverture garantie).
- **Évaluation** : `src/uq/metrics.py` — ECE, AUROC de détection d'erreur, `ood_detection_metrics` (AUROC/AUPR OOD), courbes risque-couverture.
- **Reproductibilité** : multi-seed (42–46), scripts d'agrégation, configs versionnées, docs 01→10.

### 2.2 Production scientifique
| # | Article | État |
|---|---|---|
| **P0** | *From Prediction to Confidence: a Survey of AI-based ECG Uncertainty Quantification Methods* (Sy, Ngom, Cherif Ndiaye) | **Accepté ICICT 2026** (paper 542) — survey, socle bibliographique |
| P1-art | *Hybrid Bayesian–Evidential Model … MIT-BIH* (LLNCS) | **Accepté CARI 2026** (long) — camera-ready déposé |
| P2a | *InceptionTime-EDL: Multi-Scale EDL* (IEEE + version anonyme) | Rédigé, soumis/soumissible |
| P2b | *1D-ResNet Backbone for Hybrid Bayesian–Evidential* (LLNCS) | Rédigé |
| P3-art | *Convolution, Attention, or Both? A Comparative Study* (IEEE) | Rédigé, figures faites |
| P4-art | *Conformal Evidential Deep Learning for Guaranteed-Coverage ECG Triage* | Rédigé (conf), résultats réels |
| P5-art | Version journal du conformal | En cours, résultats [TBD] |

+ `book_uq/` : manuel français sur l'UQ (ch01 rédigé, ch02–28 en stubs).

### 2.3 Correspondance code ↔ perspectives

| Élément du plan | Présent ? | Où |
|---|---|---|
| Prior bayésien sur les poids | ✅ | `bayesian_layers.py` |
| Sortie Dirichlet évidentielle | ✅ | `edl_head.py` |
| Objectif **Rényi / α-divergence** | ❌ | KL gaussien standard uniquement |
| ELBO_α + preuve de calibration asymptotique | ❌ | — |
| Reparamétrisation Gamma / logistique-normale | ❌ | — |
| Validation sur données synthétiques + ablation α | ❌ | — |
| Détection OOD (AUROC, FPR@95) | ✅ (AUROC/AUPR) | `src/uq/metrics.py` |
| Règles d'orientation clinique | 🟡 | esquissées dans l'article conformal |
| Bayesian LSTM évidentiel / longitudinal | ❌ | aucune couche récurrente dans `src/` |
| Grad-CAM / SHAP / gradients intégrés | ❌ | aucune occurrence |
| Dashboard interactif | ❌ | — |
| Branche texte / fusion multimodale | ❌ | — |
| **Données PTB-XL** | ❌ | tout est MIT-BIH (toutes les configs) |
| Données MIMIC / holter / cohorte sénégalaise | ❌ | — |

---

## 3. Écarts critiques (par ordre de blocage)

1. **Mono-dataset.** 100 % des configs sont MIT-BIH. Or P1, P2, P3 et P5 supposent tous PTB-XL, et P2/P5 supposent MIMIC-IV + cohorte sénégalaise. C'est **le goulot d'étranglement n°1** : sans PTB-XL, quatre perspectives sur cinq sont bloquées à l'étape « données ».
2. **Aucune contribution théorique.** Le cœur revendiqué de P1 (Rényi, ELBO_α, calibration asymptotique) n'existe ni en code ni en LaTeX. Or c'est ce qui justifie une cible JMLR/TPAMI. En l'état, les 6 articles produits sont tous *empiriques/comparatifs* — cible conférence, pas cible journal théorique.
3. **Zéro versant clinique.** Pas de métadonnées comorbidités, pas de biomarqueurs (HbA1c, troponine), pas de panel d'experts, pas de partenariat clinique documenté. P2 et P4 sont aujourd'hui des intentions, pas des chantiers.
4. **Zéro interprétabilité.** Ni attribution, ni dashboard. P4 est intégralement à partir de zéro.
5. **Risque de redondance éditoriale.** P2a, P2b, P3-art sont des variations « backbone × tête UQ » sur le même jeu de données. Un relecteur de journal y verra du saucissonnage. Il faut soit les positionner explicitement comme benchmark unifié, soit les fusionner. Le survey P0 aide ici : il permet de cadrer ces articles comme la *validation empirique systématique* de la taxonomie qu'il établit, plutôt que comme des contributions isolées.

6. **Le survey n'est pas encore exploité comme feuille de route.** Les verrous que P0 identifie (coût de calcul, scalabilité, absence de standards de calibration) ne sont pas repris explicitement comme questions de recherche dans les perspectives. C'est un alignement rhétorique facile à faire et qui renforcera nettement la cohérence du manuscrit.

---

## 4. Points d'appui à exploiter

- La **chaîne conformal** (`conformal.py` + checkpoints multi-seed + article P4) est le résultat le plus mûr et le plus vendable : garantie de couverture = argument clinique fort, directement réutilisable pour P3 (rejet) et P4 (règles d'orientation).
- Le **banc de 8 backbones** est un actif rare : il rend une étude d'ablation sur PTB-XL quasi immédiate une fois les données branchées.
- `book_uq/` peut absorber la partie « fondements » de P1 et servir de brouillon au chapitre théorique de la thèse.
- **Deux acceptations en poche** (ICICT 2026 + CARI 2026) : le minimum publiant est atteint tôt. Cela donne la liberté de viser des cibles ambitieuses (JMLR/TPAMI pour P1) sans pression de calendrier — argument à faire valoir auprès de l'encadrement.
- Le **survey P0** est réutilisable trois fois : chapitre 2 du manuscrit, section « related work » de chaque article suivant, et grille de comparaison pour les tableaux de benchmark.

---

## 5. Priorités recommandées (6 prochains mois)

**Priorité 1 — Débloquer les données (4–6 semaines).**
Intégrer PTB-XL au pipeline (loader + manifests + config), rejouer les 8 backbones existants dessus. Livrable : tableau multi-dataset. Débloque P1, P2, P3, P5.

**Priorité 2 — Écrire la théorie de P1 (2–3 mois, en parallèle).**
Dériver ELBO_α, coder la α-divergence dans `hybrid_model.py`, valider sur synthétique, ablation sur α. C'est la contribution qui fait passer la thèse de « étude comparative » à « contribution méthodologique ».

**Priorité 3 — Étendre P3 avec l'existant (1 mois).**
FPR@95 + protocole OOD formalisé (bruit, électrodes, pathologies rares) — 80 % de l'outillage est déjà là. Bon rapport effort/publication.

**Différer :** P4 (validation clinique) et P5 (multimodal) tant que P1 n'est pas écrit et que les données cliniques ne sont pas contractualisées. Engager en revanche **dès maintenant** les démarches d'accès aux données de comorbidités — c'est le délai administratif le plus long du projet.

---

## 6. Action de sécurité immédiate

⚠️ `docs/INDEX.md` contient en clair un **token GitHub personnel** (`ghp_…`). Il doit être **révoqué sur github.com/settings/tokens** et retiré du fichier. S'il a déjà été commité, il faut aussi purger l'historique.
