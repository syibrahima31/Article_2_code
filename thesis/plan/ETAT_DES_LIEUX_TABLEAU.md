# État des lieux — version tableaux
Thèse ECG / Quantification d'incertitude · 20 juillet 2026 · Réf. `PerspectiveTheseISy.pdf`

---

## Tableau 1 — Avancement par perspective

| # | Perspective | Avancement | Acquis | Manque | Verrou bloquant |
|---|---|---|---|---|---|
| P1 | Fondements théoriques + entraînement stable (Rényi / ELBO_α) | **~25 %** | Modèle hybride bayésien-évidentiel implémenté et publié | Théorie : α-divergence, ELBO_α, calibration asymptotique, reparamétrisation Dirichlet | Aucune α-divergence codée ; pas de PTB-XL |
| P2 | UQ + calibration + interactions MCV–MNT | **~5 %** | ECE, diagrammes de fiabilité, conformal | Données comorbidités, biomarqueurs, score de risque | Aucune cohorte diabète / cancer accessible |
| P3 | Robustesse OOD + suivi longitudinal | **~35 %** | Détection OOD (AUROC/AUPR), rejet, courbes risque-couverture | FPR@95, protocole OOD formalisé, modèle temporel | Aucune couche récurrente dans `src/` |
| P4 | Interprétabilité + validation clinique | **~0 %** | — | Attribution bayésienne, dashboard, panel d'experts, SUS | Tout à construire ; pas de partenariat clinique |
| P5 | Multimodal Transformer + télémédecine | **~10 %** | Backbone Transformer ECG | Branche texte, fusion, explicabilité multimodale | Pas de données textuelles (MIMIC-IV / cohorte SN) |

---

## Tableau 2 — Production scientifique

| # | Article | Type | Cible | État |
|---|---|---|---|---|
| **P0** | *From Prediction to Confidence: a Survey of AI-based ECG UQ Methods* | Survey | ICICT 2026 | ✅ **Accepté** (paper 542) |
| **P1-art** | *Hybrid Bayesian–Evidential Model … MIT-BIH* | Empirique | CARI 2026 (long) | ✅ **Accepté** — camera-ready déposé |
| P2a | *InceptionTime-EDL: Multi-Scale Evidential DL* | Empirique | IEEE | 📝 Rédigé (+ version anonyme) |
| P2b | *1D-ResNet Backbone for Hybrid Bayesian–Evidential* | Empirique | LLNCS | 📝 Rédigé |
| P3-art | *Convolution, Attention, or Both? A Comparative Study* | Benchmark | IEEE | 📝 Rédigé, figures faites |
| P4-art | *Conformal EDL for Guaranteed-Coverage ECG Triage* | Méthodo | Conf (IEEE + LLNCS) | 📝 Rédigé, résultats réels |
| P5-art | Version journal du conformal | Extension | Journal | 🚧 En cours, résultats [TBD] |
| — | `book_uq/` — manuel français UQ | Ouvrage | — | 🚧 ch01 rédigé, ch02–28 stubs |

**Bilan : 2 acceptés · 4 rédigés · 1 en cours.**

---

## Tableau 3 — Correspondance code ↔ plan

| Élément requis par le plan | État | Emplacement / commentaire |
|---|---|---|
| Prior bayésien sur les poids | ✅ | `src/models/bayesian_layers.py` |
| Sortie Dirichlet évidentielle | ✅ | `src/models/edl_head.py` |
| Modèle hybride bayésien-évidentiel | ✅ | `src/models/hybrid_model.py` |
| Prédiction conforme (couverture garantie) | ✅ | `src/models/conformal.py` (APS/RAPS) |
| Backbones (8) | ✅ | SimpleCNN, ResNet1D, xResNet, MSResNet, ConvNeXt, InceptionTime ×2, Transformer |
| Métriques calibration (ECE, fiabilité) | ✅ | `src/uq/metrics.py` |
| Détection OOD (AUROC, AUPR) | ✅ | `src/uq/metrics.py` |
| Multi-seed + reproductibilité | ✅ | seeds 42–46, scripts d'agrégation |
| **Objectif Rényi / α-divergence** | ❌ | KL gaussien standard uniquement |
| **ELBO_α + calibration asymptotique** | ❌ | Absent du code et du LaTeX |
| Reparamétrisation Gamma / logistique-normale | ❌ | — |
| Validation synthétique + ablation α | ❌ | — |
| FPR@95 TPR | ❌ | Seuls AUROC/AUPR calculés |
| Règles d'orientation clinique | 🟡 | Esquissées dans l'article conformal |
| Bayesian LSTM évidentiel (longitudinal) | ❌ | Aucune couche récurrente |
| Grad-CAM / SHAP / gradients intégrés | ❌ | Aucune occurrence dans `src/` |
| Dashboard interactif | ❌ | — |
| Branche texte / fusion multimodale | ❌ | — |

---

## Tableau 4 — Couverture des données

| Jeu de données | Requis par | État | Impact du manque |
|---|---|---|---|
| MIT-BIH | P1 (validation) | ✅ Intégré — 16 configs | — |
| **PTB-XL** | P1, P2, P3, P5 | ❌ **Absent** | 🔴 Bloque 4 perspectives sur 5 |
| Métadonnées diabète / cancer | P2 | ❌ Absent | 🔴 P2 impossible |
| UK Biobank / cardio-oncologie | P2 | ❌ Absent | 🔴 P2 impossible |
| Cohorte sénégalaise | P2, P5 | ❌ Absent | 🟠 Différenciation locale perdue |
| MIMIC-III/IV (holter, notes) | P3, P5 | ❌ Absent | 🟠 Bloque longitudinal + multimodal |
| Pathologies rares (Brugada) + artéfacts | P3 | ❌ Absent | 🟠 Protocole OOD incomplet |

---

## Tableau 5 — Écarts critiques

| Rang | Écart | Gravité | Conséquence si non traité |
|---|---|---|---|
| 1 | Mono-dataset MIT-BIH | 🔴 Critique | 4 perspectives restent au stade « données » |
| 2 | Aucune contribution théorique | 🔴 Critique | Thèse perçue comme étude comparative ; JMLR/TPAMI inatteignable |
| 3 | Versant clinique inexistant (P2, P4) | 🟠 Élevée | Promesse « aide à la décision clinique » non tenue |
| 4 | Zéro interprétabilité | 🟠 Élevée | P4 entièrement à partir de zéro |
| 5 | Redondance éditoriale P2a/P2b/P3 | 🟡 Modérée | Soupçon de saucissonnage en relecture |
| 6 | Verrous du survey non repris comme questions de recherche | 🟡 Modérée | Perte de cohérence narrative du manuscrit |

---

## Tableau 6 — Points d'appui

| Actif | Nature | Réutilisation immédiate |
|---|---|---|
| Survey P0 accepté | Bibliographique | Chapitre 2 du manuscrit + related-work de chaque article + grille de benchmark |
| 2 acceptations acquises | Stratégique | Liberté de viser des cibles ambitieuses sans pression de calendrier |
| Chaîne conformal (code + checkpoints + article) | Méthodologique | Réutilisable directement pour P3 (rejet) et P4 (règles d'orientation) |
| Banc de 8 backbones | Expérimental | Ablation PTB-XL quasi immédiate une fois les données branchées |
| `book_uq/` | Rédactionnel | Absorbe les fondements de P1, brouillon du chapitre théorique |

---

## Tableau 7 — Priorités (6 prochains mois)

| Priorité | Action | Durée | Livrable | Débloque |
|---|---|---|---|---|
| **1** | Intégrer PTB-XL au pipeline, rejouer les 8 backbones | 4–6 sem. | Tableau multi-dataset | P1, P2, P3, P5 |
| **2** | Dériver ELBO_α, coder l'α-divergence, valider sur synthétique | 2–3 mois (parallèle) | Contribution théorique | P1 → cible journal |
| **3** | FPR@95 + protocole OOD formalisé (bruit, électrodes, rares) | 1 mois | Article P3 | P3 |
| **4** | Démarches d'accès aux données de comorbidités | ⚠️ **Démarrer maintenant** | Conventions signées | P2 (délai admin le plus long) |
| **5** | Aligner les verrous du survey sur les questions de recherche | 1 sem. | Cohérence du manuscrit | Tout |
| — | P4 (validation clinique), P5 (multimodal) | Différé | — | Après P1 + données |

---

## Tableau 8 — Action de sécurité

| Sévérité | Problème | Emplacement | Action |
|---|---|---|---|
| 🔴 Urgent | Token GitHub personnel en clair (`ghp_…`) | `docs/INDEX.md`, fin de fichier | Révoquer sur github.com/settings/tokens, retirer la ligne, purger l'historique si commité |
