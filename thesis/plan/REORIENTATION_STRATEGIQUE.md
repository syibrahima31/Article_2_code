# Réorientation stratégique de la thèse
20 juillet 2026 · Horizon soutenance : 18–24 mois (cible **avril 2028**) · Pas d'accès clinique · Sous-ensemble défendable autorisé

---

## 1. Le pivot en une phrase

> **On abandonne la dépendance à un partenariat clinique, et on récupère le cœur clinique de la thèse par les données publiques.**

Le plan initial suppose des cohortes contractualisées (comorbidités, cardio-oncologie, cohorte sénégalaise). Sans elles, P2 et P4 sont morts — et avec eux la promesse « aide à la décision clinique » qui justifie toute la thèse.

**Mais cette dépendance est en partie évitable.** `MIMIC-IV-ECG` (≈800 000 ECG, ≈160 000 patients) est chaînable au module hospitalier de MIMIC-IV, qui contient les **codes CIM-10 (diabète, cancer du poumon)** et les **résultats de laboratoire (HbA1c, troponine)** — exactement les variables exigées par la Perspective 2. L'accès ne demande aucun partenariat : formation CITI + accréditation PhysioNet, quelques semaines de délai administratif.

**Conséquence : P2 passe de « impossible » à « faisable sur données publiques ».** C'est le levier le plus important de cette réorientation, et il conditionne le calendrier — d'où l'action n°1 ci-dessous.

---

## 2. Structure cible : 3 piliers au lieu de 5 axes

| Pilier | Contenu | Contribution revendiquée | Article cible | Dépendances |
|---|---|---|---|---|
| **A — Théorie** | Modèle hybride bayésien-évidentiel à α-divergence de Rényi : ELBO_α, décomposition des incertitudes, stabilité numérique, ablation sur α | Méthodologique — **le cœur de la thèse** | JMLR / TPAMI (ou IEEE TNNLS en repli) | ❇️ **Aucune** — entièrement sous votre contrôle |
| **B — Généralisation** | Benchmark unifié : 8 backbones × {softmax, EDL, bayésien, hybride, conformal} sur MIT-BIH **+ PTB-XL** | Empirique — absorbe et consolide les 3 articles backbone existants | IEEE JBHI / Computers in Biology and Medicine | PTB-XL (public, immédiat) |
| **C — Fiabilité en déploiement** | OOD (FPR@95, artéfacts, pathologies rares) + couverture conforme **par sous-groupe de comorbidité** (diabète, cancer du poumon) sur MIMIC-IV-ECG | Clinique — sauve la promesse « aide à la décision » | IEEE JBHI / npj Digital Medicine | MIMIC-IV (accréditation) |

**Le manuscrit se défend sur A + B + C**, avec P0 (survey) en chapitre 2. Cinq chapitres, trois contributions distinctes, deux publications déjà acquises.

---

## 3. Décisions d'abandon (explicites et assumées)

| Élément | Décision | Justification |
|---|---|---|
| P4 — Validation clinique sur panel d'experts | ❌ **Abandonné** | Nécessite un recrutement de cardiologues + protocole éthique : hors budget-temps sans partenariat |
| P4 — Dashboard interactif | ❌ **Abandonné comme contribution** | Peut rester une démo d'illustration en annexe, pas un chapitre |
| P5 — Multimodal / télémédecine | ⏸️ **Reporté en perspective post-thèse** | Faisable techniquement (notes MIMIC-IV) mais c'est une 4ᵉ contribution : trop pour 21 mois |
| P3 — Volet longitudinal (Bayesian LSTM) | ⏸️ **Reporté** | Demande une architecture nouvelle + données holter ; garder seulement le volet OOD |
| Cohorte sénégalaise | ⏸️ **Sortie du chemin critique** | Reste un objectif d'après-thèse ; ne doit bloquer aucun chapitre |
| Interprétabilité (SHAP, Grad-CAM) | 🟡 **Réduit** | Une section d'analyse dans le pilier C, pas un chapitre autonome |

**Règle de conduite :** tout ce qui dépend d'un tiers (comité d'éthique, hôpital, panel) sort du chemin critique. Ce qui dépend uniquement de vous y reste.

---

## 4. Calendrier (21 mois)

| Phase | Période | Chantiers | Jalon |
|---|---|---|---|
| **0 — Déblocage** | Semaine 1 | ⚠️ Lancer la formation CITI + demande d'accréditation PhysioNet (MIMIC-IV) · Révoquer le token GitHub | Dossier déposé |
| **1 — Socle** | Août–Oct 2026 (3 mois) | Intégrer PTB-XL au pipeline · Rejouer les 8 backbones · Fusionner paper2a/2b/3 en **un** benchmark | **Pilier B soumis** |
| **2 — Théorie** | Oct 2026–Avr 2027 (6 mois) | Dériver ELBO_α · Coder l'α-divergence dans `hybrid_model.py` · Validation synthétique · Ablation α · Preuve de calibration asymptotique | **Pilier A soumis** (jalon le plus important) |
| **3 — Fiabilité** | Avr–Oct 2027 (6 mois) | MIMIC-IV-ECG + extraction CIM-10 · Sous-groupes comorbidités · FPR@95 + protocole OOD · Conformal par sous-groupe | **Pilier C soumis** |
| **4 — Manuscrit** | Oct 2027–Avr 2028 (6 mois) | Rédaction · Révisions des trois articles · Préparation soutenance | **Soutenance** |

Les phases 1 et 2 se chevauchent volontairement : la théorie s'écrit pendant que les calculs PTB-XL tournent.

---

## 5. Ce qui change concrètement par rapport au plan initial

| Dimension | Plan initial | Plan réorienté |
|---|---|---|
| Nombre d'axes | 5 | **3 piliers** |
| Cœur de la thèse | Réparti sur 5 axes | **Concentré sur la théorie (A)** |
| Données cliniques | Cohortes contractualisées | **Données publiques accréditées (MIMIC-IV)** |
| Validation clinique | Panel d'experts | **Analyse par sous-groupes rétrospective** |
| Articles backbone existants | 3 articles séparés | **1 benchmark consolidé** |
| Chemin critique | Dépend de tiers | **Dépend de vous seul** (sauf accréditation, lancée S1) |

---

## 6. Risques et parades

| Risque | Probabilité | Parade |
|---|---|---|
| Accréditation PhysioNet refusée ou tardive | Faible | Lancée en semaine 1 ; pilier C repliable sur PTB-XL + sous-groupes âge/sexe |
| Dérivation ELBO_α théoriquement bloquante | **Moyenne** | Repli : contribution empirique sur l'effet de α (toujours publiable en TNNLS/JBHI), sans les garanties asymptotiques |
| Refus JMLR/TPAMI (délais longs) | Élevée | Soumettre tôt (phase 2), repli TNNLS ; ne jamais faire dépendre la soutenance d'une acceptation |
| Biais de sélection MIMIC-IV (population USI américaine) | Certaine | À assumer explicitement en limitation — c'est une analyse rétrospective, pas une validation clinique |
| Reproche de saucissonnage sur les backbones | Moyenne | Réglé par la fusion en un benchmark unique (phase 1) |

---

## 7. Les trois choses à faire cette semaine

1. **Déposer la demande d'accréditation PhysioNet** (formation CITI « Data or Specimens Only Research »). C'est le seul délai administratif du plan — tout le pilier C en dépend.
2. **Révoquer le token GitHub** exposé dans `docs/INDEX.md`.
3. **Valider ce recentrage avec votre directeur** — l'argumentaire est au §3 : ce n'est pas un renoncement, c'est le remplacement d'une dépendance externe par une contribution théorique que vous maîtrisez seul.
