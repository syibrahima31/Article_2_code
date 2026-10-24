> Ce document **remplace** `REORIENTATION_STRATEGIQUE.md` (qui proposait de réduire à 3 piliers).
> Décision retenue : **les 5 axes sont conservés**, réordonnancés selon les acquis.

# Réorientation logique — les 5 axes conservés
20 juillet 2026 · Horizon 18–24 mois (extensible) · Acquis : **2 acceptés · 2 soumis · 2 rédigés non soumis · 1 en cours**

---

## 0. Portefeuille éditorial réel

| Article | Axe servi | Statut | Nature de l'acquis |
|---|---|---|---|
| P0 — Survey UQ ECG (ICICT 2026) | Socle / chap. 2 | ✅ **Accepté** | 🟢 Acquis ferme |
| Hybrid Bayesian–Evidential (CARI 2026) | P1 (volet empirique) | ✅ **Accepté** | 🟢 Acquis ferme |
| Conformal EDL — Guaranteed Coverage | P3 | 📤 **Soumis** | 🟡 Sous revue — **non banké** |
| InceptionTime-EDL | Benchmark | 📤 **Soumis** | 🟡 Sous revue — **non banké** |
| 1D-ResNet Hybrid | Benchmark | 📝 Rédigé, **non soumis** | 🔴 **Capital mort** |
| Convolution, Attention or Both? | Benchmark | 📝 Rédigé, **non soumis** | 🔴 **Capital mort** |
| Conformal — version journal | P3 | 🚧 En cours, résultats [TBD] | ⚪ Chantier |

**Deux constats qui pilotent la suite :**

1. **Deux articles terminés dorment sans être soumis.** C'est le gisement le plus rentable du projet : zéro coût de recherche, valeur immédiate. À traiter cette semaine (voir §8).
2. **L'acquis de P3 n'est pas banké.** Le conformal est sous revue : son sort ne dépend plus de vous pendant 3–6 mois. Le calendrier ne doit donc pas *supposer* son acceptation.

---

## 1. Le principe de la réorientation

Le plan initial ordonne les axes par **logique intellectuelle** : théorie → clinique → robustesse → explicabilité → multimodal.
Votre trajectoire réelle a suivi l'ordre inverse : vous avez construit et validé empiriquement **avant** de formaliser.

> **La réorientation ne change pas les 5 axes. Elle change leur ordre d'exécution et le format de leurs livrables, pour que chaque axe parte d'un acquis au lieu de partir de zéro.**

Deux leviers rendent les 5 axes tenables :

| Levier | Effet |
|---|---|
| **A. Réordonnancer par taux d'acquis** | On termine d'abord ce qui est à 60 %, pas ce qui est à 0 %. Chaque axe clôturé finance le suivant en crédibilité. |
| **B. Calibrer le format au lieu de l'ambition** | Les 5 axes ne doivent pas tous viser une revue majeure. 2 axes en conférence = même couverture du plan pour un tiers de l'effort. |

---

## 2. Taux d'acquis réel par axe

| Axe | Intitulé | Acquis mobilisable | Reste à faire | % |
|---|---|---|---|---|
| **P3** | Robustesse OOD + longitudinal | Conformal **soumis** (🟡 non banké), OOD AUROC/AUPR, rejet, checkpoints multi-seed | FPR@95, protocole OOD formalisé, volet temporel | **~45 %** |
| **P1** | Fondements Rényi / ELBO_α | Modèle hybride implémenté + **accepté CARI 2026** (🟢 ferme), 8 backbones, multi-seed | Toute la théorie : ELBO_α, α-divergence, calibration asymptotique | **~30 %** |
| **P5** | Multimodal télémédecine | Backbone Transformer, tête EDL, survey ICICT couvrant la fusion | Branche texte, fusion, explicabilité multimodale | **~15 %** |
| **P2** | MCV–MNT, comorbidités | Outillage calibration (ECE, fiabilité), conformal par sous-groupe réutilisable | Données comorbidités, score de risque | **~10 %** |
| **P4** | Interprétabilité + validation | *(rien)* — mais le dashboard est mutualisable avec P5 | Attribution, dashboard, étude utilisateur | **~5 %** |

**Ordre d'exécution retenu : P3 → P1 → P2 → P4+P5.** On n'attaque jamais un axe à 5 % tant qu'un axe à 55 % n'est pas clos.

---

## 3. Les trois économies structurelles

Ce sont elles qui font tenir 5 axes là où le plan initial en demandait 5 indépendants.

| # | Économie | Détail | Gain |
|---|---|---|---|
| **É1** | **PTB-XL sert 4 axes d'un coup** | Une seule intégration au pipeline alimente P1 (validation), P2 (sous-groupes), P3 (OOD), P5 (branche ECG) | ~3 mois économisés |
| **É2** | **Le dashboard de P4 = le dashboard de P5** | Le plan décrit deux tableaux de bord (« uncertainty-driven » en P4, « télémédecine » en P5). C'est **le même artefact** : un seul développement, deux articles | ~4 mois économisés |
| **É3** | **MIMIC-IV débloque P2 *et* P5** | `MIMIC-IV-ECG` (~800k ECG) chaîné au module hospitalier fournit les codes CIM-10 (diabète, cancer du poumon) et les labos (HbA1c, troponine) **pour P2**, et les notes cliniques **pour P5**. Une seule accréditation PhysioNet | Débloque 2 axes sans partenariat |

**É3 est le point critique** : il remplace les cohortes contractualisées (inaccessibles) par des données publiques accréditées. P2 passe de « impossible » à « faisable ».

### ⚠️ Correction de É2 — la fusion des articles backbone

Ma recommandation précédente (« fusionner les 3 articles backbone en un seul ») est **caduque** : InceptionTime-EDL est déjà soumis, on ne le retire pas.

| Article | Décision révisée |
|---|---|
| InceptionTime-EDL | 📤 Soumis — **laisser suivre son cours**, ne pas y toucher |
| 1D-ResNet Hybrid | 🔀 **Fusionner** avec le suivant |
| Convolution, Attention or Both? | 🔀 **Fusionner** + étendre à PTB-XL → benchmark unifié |

**Résultat : 2 articles backbone au lieu de 3.** La défense en soutenance devient : « InceptionTime = étude de cas d'un backbone multi-échelle ; le benchmark = la comparaison systématique ». Deux objets distincts, plus de reproche de saucissonnage.

---

## 4. Format des livrables — recalibré

Le plan initial vise Lancet Digital Health / JAMIA pour P4 et P5. Ce n'est pas tenable dans le temps restant, et ce n'est pas nécessaire pour couvrir les axes.

| Axe | Cible initiale | **Cible retenue** | Justification |
|---|---|---|---|
| P1 | JMLR / TPAMI | **JMLR ou IEEE TNNLS** (repli assumé) | Seul axe qui mérite l'ambition maximale : c'est la contribution théorique |
| P2 | Lancet DH / npj / JBHI | **IEEE JBHI** | Rétrospectif sur MIMIC-IV : JBHI est la cible juste, Lancet DH ne l'est pas |
| P3 | MedIA / TBME | **IEEE TBME** ou **MICCAI** | Déjà mûr, diffusion rapide possible |
| P4 | Lancet DH / npj / JMIR | **Conférence (CARI / AMIA)** ⬇️ | Sans panel d'experts formel, le format court est honnête et suffit à couvrir l'axe |
| P5 | JAMIA / JBHI | **Conférence (AMIA / MICCAI)** ⬇️ | Démonstrateur : le format conférence valorise mieux une preuve de concept |

**Effet net : les 5 axes sont couverts, l'effort total baisse d'environ 30 %.**

---

## 5. Calendrier — 5 axes en 27 mois (soutenance ~oct. 2028)

| Phase | Période | Axe travaillé | Chantiers | Jalon |
|---|---|---|---|---|
| **0** | Semaine 1 | — | ⚠️ Accréditation PhysioNet (CITI) · **Soumettre les 2 articles rédigés qui dorment** · Révoquer le token GitHub | Dossier déposé + 4 articles en circulation |
| **1** | Août–Déc 2026 | **P3** + socle | Intégrer PTB-XL (É1) · FPR@95 + protocole OOD · Fusionner ResNet + Backbone-study, étendre à PTB-XL · **Préparer les réponses aux relecteurs** (conformal, inception) | Benchmark soumis · P3-journal avancé |
| **2** | Jan–Sep 2027 | **P1** | Dériver ELBO_α · Coder l'α-divergence · Validation synthétique · Ablation α | **P1 soumis** ← jalon décisif |
| **3** | Juin 2027–Fév 2028 | **P2** | MIMIC-IV : extraction CIM-10 + labos · Sous-groupes comorbidités · Score de risque calibré | **P2 soumis** |
| **4** | Fév–Août 2028 | **P4 + P5** | Attribution bayésienne · **Dashboard mutualisé** (É2) · Branche texte + fusion · Étude utilisateur légère | **P4 et P5 soumis** |
| **5** | Juin–Oct 2028 | — | Rédaction manuscrit · Révisions · Soutenance | **Soutenance** |

Les phases 2 et 3 se chevauchent de 4 mois : les calculs MIMIC-IV tournent pendant la rédaction théorique.

---

## 6. L'arbitrage à assumer

| | 3 piliers (21 mois) | **5 axes (27 mois)** |
|---|---|---|
| Fidélité au plan initial | Partielle | ✅ Totale |
| Durée | Avr. 2028 | Oct. 2028 (**+6 mois**) |
| Publications | 3 + 2 acquises | 5 + 2 acquises |
| Profondeur par axe | Élevée | Moyenne (P4/P5 en format court) |
| Risque | Faible | Moyen (dépend du respect des jalons) |

**Le coût des 5 axes est de 6 mois.** C'est un arbitrage légitime, mais il doit être posé explicitement à votre directeur — pas subi. Si le financement s'arrête avant, le repli est prévu : P4 et P5 étant en fin de parcours et en format conférence, ils peuvent être abandonnés sans déstabiliser le manuscrit.

---

## 7. Les points de non-négociable

| # | Règle | Pourquoi |
|---|---|---|
| 1 | **P1 doit être soumis avant fin sept. 2027** | C'est la seule contribution théorique. Si elle glisse, la thèse redevient une étude comparative. |
| 2 | **L'accréditation PhysioNet part cette semaine** | Seul délai administratif du plan ; P2 et P5 en dépendent tous les deux. |
| 3 | **ResNet + Backbone-study fusionnent en un benchmark** (InceptionTime reste à part, déjà soumis) | Sinon, reproche de saucissonnage garanti en soutenance. |
| 4 | **Le dashboard se développe une fois** | Le développer deux fois coûte un axe entier. |
| 5 | **Point de décision théorique au mois 4 de la phase 2** | Si l'ELBO_α bloque, replier P1 sur une contribution empirique (effet de α) sans perdre la phase. |
| 6 | **Aucun article terminé ne doit dormir plus de 2 semaines** | Un article non soumis a une valeur nulle : ni citation, ni ligne au CV, ni chapitre défendable. |

---

## 7 bis. Plan de contingence — les 2 articles sous revue

Le calendrier ne suppose **jamais** leur acceptation.

| Scénario | Conformal (P3) | InceptionTime | Réaction |
|---|---|---|---|
| Accepté | 🟢 P3 banké à 45 % | 🟢 Benchmark renforcé | Poursuivre le calendrier tel quel |
| Révision majeure | Prévoir 4–6 sem. | Prévoir 3–4 sem. | Absorber en phase 1 — la marge est prévue |
| Rejet | Resoumettre ailleurs en réutilisant la version journal en cours | Resoumettre en conférence | ⚠️ Ne **pas** laisser le rejet retarder P1 : la phase 2 démarre quoi qu'il arrive |

**Règle absolue : le sort de P1 ne dépend d'aucune décision de relecteur.** C'est ce qui rend la soutenance robuste.

---

## 8. À faire cette semaine

| # | Action | Coût | Effet |
|---|---|---|---|
| 1 | **Choisir une cible et soumettre `1D-ResNet Hybrid`** *(ou décider explicitement de le fusionner)* | ~2 jours | Transforme du capital mort en acquis |
| 2 | **Idem pour `Convolution, Attention or Both?`** | ~2 jours | Idem |
| 3 | **Déposer l'accréditation PhysioNet** (CITI « Data or Specimens Only Research ») | 1 h + délai | Débloque P2 **et** P5 |
| 4 | **Révoquer le token GitHub** de `docs/INDEX.md` | 5 min | Sécurité |
| 5 | **Poser l'arbitrage des 6 mois au directeur** (tableau §6 + recalibrage §4) | 1 réunion | Valide la trajectoire à 5 axes |

**L'action 1–2 est la plus rentable du projet entier** : deux articles finis, zéro recherche supplémentaire, et le portefeuille passe de 2 à 4 articles en circulation.

⚠️ Une seule précaution : si vous fusionnez ResNet + Backbone-study (É2 révisé), **ne les soumettez pas séparément** — tranchez d'abord entre « soumettre tel quel maintenant » et « fusionner puis soumettre en phase 1 ». Les deux options se défendent ; l'indécision, non.
