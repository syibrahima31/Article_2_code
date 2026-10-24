# Glossaire Debutant (Niveau Zero)

Ce fichier explique les concepts du projet en mode tres simple.
Objectif: te donner le vocabulaire minimum pour lire le code, lancer les commandes, et comprendre les resultats.

## 1. Concepts de base (informatique)

### Script
Un fichier qui contient des instructions executees par Python.
Exemple: `src/main.py`.

### Module
Un fichier Python importe par un autre fichier.
Exemple: `src/uq/metrics.py`.

### Package
Un dossier Python avec plusieurs modules.
Exemple: `src/models/`.

### Terminal
Fenetre texte ou tu lances des commandes.
Exemple: `python -m src.main --config configs/mitdb_article.yaml`.

### Configuration (`.yaml`)
Fichier de parametres pour controler un run sans toucher au code.
Exemple: `configs/mitdb_article.yaml`.

### Seed
Nombre fixe qui controle l'aleatoire.
Si tu gardes la meme seed, tu peux reproduire le meme run (en general).

## 2. Concepts de base (Machine Learning)

### Dataset
Ensemble des donnees.
Ici: segments ECG MIT-BIH.

### Classe
Categorie a predire.
Ici: `N`, `S`, `V`, `F`, `Q`.

### Label
La "bonne reponse" pour un exemple.
Exemple: ce battement ECG est de classe `V`.

### Train / Validation / Test
- Train: sert a apprendre.
- Validation: sert a regler les hyperparametres.
- Test: sert a mesurer la performance finale.

### In-distribution (ID)
Donnees du meme type que ce que le modele a vu en apprentissage.

### Out-of-distribution (OOD)
Donnees hors du support d'apprentissage.
Dans ce projet: OOD = classe exclue (`Q`) pendant l'entrainement.

## 3. Concepts de base (Deep Learning)

### Modele
Fonction parametree qui transforme une entree ECG en prediction.

### Poids (weights)
Parametres internes appris par le modele.

### Layer (couche)
Brique de calcul dans le reseau.
Exemple: `Linear`, `ReLU`, `Dropout`.

### Logits
Scores bruts avant probabilites.

### Softmax
Transforme les logits en probabilites qui somment a 1.

### Loss (fonction de cout)
Mesure l'erreur du modele.
Le but de l'entrainement est de minimiser cette loss.

### Optimizer
Algorithme qui met a jour les poids pour reduire la loss.

### Epoch
Un passage complet sur le jeu d'entrainement.

### Batch
Petit groupe d'exemples traite en une fois.

### Learning rate (`lr`)
Taille du pas de mise a jour.
Trop grand: instable. Trop petit: tres lent.

### Overfitting
Le modele apprend trop le train et generalise mal.

### Early stopping
Arret automatique si la validation ne s'ameliore plus.

## 4. Modeles utilises dans ce projet

### `softmax`
Modele standard deterministe.

### `mc_dropout`
Dropout actif a l'inference + plusieurs passes.
Donne une estimation d'incertitude via variabilite des predictions.

### `deep_ensemble`
Plusieurs modeles entraines separement.
Prediction finale = moyenne des modeles.

### `edl`
Evidential Deep Learning.
Le modele produit de "l'evidence" pour construire une distribution Dirichlet.

### `bnn`
Bayesian Neural Network.
Les poids sont traites comme des distributions (pas des valeurs fixes).

### `hybrid`
Combine BNN + EDL.
Idee: capter l'incertitude des poids et le manque d'evidence en sortie.

## 5. Incertitude (concept central de l'article)

### Incertitude aleatoire
Incertitude due aux donnees elles-memes (bruit, ambiguite).

### Incertitude epistemique
Incertitude due au manque de connaissance du modele (parametres).

### Evidence (EDL)
Quantite de "preuve" que le modele a pour une prediction.
Faible evidence = prediction moins fiable.

### Dirichlet
Distribution sur des probabilites.
En EDL, elle sert a modeliser confiance + incertitude.

## 6. Termes bayesiens importants

### Prior
Hypothese initiale sur les poids (avant voir les donnees).

### Posterior
Connaissance mise a jour apres avoir vu les donnees.

### KL divergence
Distance entre deux distributions.
Ici, elle regularise le modele bayesien pour rester raisonnable vs le prior.

### Reparameterization trick
Technique pour echantillonner des poids et permettre l'apprentissage par gradient.

## 7. Loss hybride (coeur du papier)

Forme generale:

\[
\mathcal{L}_{Hybrid} =
\lambda_{cls}\mathcal{L}_{cls}
+
\lambda_{edl}\mathcal{L}_{edl}
+
\lambda_{kl}\mathrm{KL}(q_\phi(w)\|p(w))
\]

Interpretation simple:
- `L_cls`: bien classer les exemples ID.
- `L_edl`: apprendre une evidence utile.
- `KL`: regulariser la partie bayesienne.

Les coefficients `lambda_*` controlent le compromis.

## 8. Calibration et fiabilite

### Calibration
Si le modele dit "90% de confiance", il devrait avoir raison environ 90% du temps.

### ECE
Mesure l'ecart entre confiance et precision.
Plus bas = mieux.

### Brier score
Erreur quadratique sur les probabilites.
Plus bas = mieux.

### Reliability diagram
Graphique pour visualiser la calibration.

### Selective prediction
Le modele peut refuser les cas incertains.
Objectif: mieux repondre sur les cas gardes.

## 9. Metriques de performance

### Accuracy
Part des predictions correctes.

### Precision
Quand le modele predit une classe, a quelle frequence il a raison.

### Recall
Capacite a retrouver les vrais exemples d'une classe.

### F1-score
Compromis precision/recall.

### F1-macro
Moyenne du F1 par classe (chaque classe compte pareil).
Important quand les classes sont desequilibrees.

### AUROC
Capacite globale a separer deux groupes (ex: ID vs OOD).
Plus haut = mieux.

### AUPR
Precision-rappel integres sur tous les seuils.
Utile en cas de desequilibre.

### TNR@TPR95
Specificite quand on force 95% de rappel.
Souvent difficile en OOD.

## 10. Pourquoi le multi-seed est important

Un seul run peut donner une impression trompeuse.
Avec plusieurs seeds:
- tu vois la moyenne reelle,
- tu vois la variabilite (`std`),
- tu evites de conclure sur un "run chanceux".

## 11. Lecture rapide des fichiers de sortie

### `outputs/.../summary_table.csv`
Resume des metriques par modele.

### `outputs/.../classification_report_<model>.json`
Details du modele.

### `outputs/.../reliability_diagram_<model>.png`
Calibration visuelle.

### `outputs/.../ood_roc_<model>.png`
Courbe ROC pour OOD.

### `outputs/.../confusion_matrix_<model>.png`
Ou le modele se trompe par classe.

## 12. Commandes utiles (debutant)

### Run principal article
```bash
python -m src.main --config configs/mitdb_article.yaml
```

### Multi-seed (42 a 46)
```bash
bash scripts/run_multiseed.sh configs/mitdb_article.yaml 42,43,44,45,46
```

### Agreger les runs multi-seed
```bash
python scripts/summarize_multiseed.py \
  --pattern 'outputs/mitdb_article_seed*/summary_table.csv' \
  --output outputs/mitdb_article_multiseed_summary.csv \
  --formatted-output outputs/mitdb_article_multiseed_summary_formatted.csv \
  --raw-output outputs/mitdb_article_multiseed_all_runs.csv
```

## 13. Mini-resume ultra simple

Le projet compare plusieurs modeles pour classer des ECG.
Le point cle n'est pas seulement "avoir la meilleure accuracy", mais aussi:
- savoir quand le modele est incertain,
- detecter les cas hors distribution,
- et mesurer la stabilite des resultats avec plusieurs seeds.

Si tu comprends ce fichier, tu as la base pour lire le papier et le code sans te perdre.

---

## 14. Theorie approfondie (niveau intermediaire)

Cette partie va plus loin sur le "pourquoi mathematique".

## 15. Base probabiliste de la classification

### 15.1 Objectif d'un classifieur
Un modele de classification cherche a approximer:
\[
p_\theta(y \mid x)
\]
avec:
- `x`: signal ECG,
- `y`: classe vraie,
- `theta`: parametres (poids du reseau).

### 15.2 Pourquoi la Cross-Entropy est utilisee
La cross-entropy est equivalente a minimiser la negative log-likelihood:
\[
\mathcal{L}_{CE} = -\frac{1}{N}\sum_{i=1}^{N}\log p_\theta(y_i \mid x_i)
\]
Si la probabilite donnee a la vraie classe est faible, la penalite est forte.

Intuition:
- CE pousse le modele a donner une forte proba a la bonne classe,
- CE seule ne dit rien sur la qualite de l'incertitude hors distribution.

## 16. Theorie Bayesienne (BNN)

### 16.1 Idee centrale
Dans un reseau classique, les poids sont fixes apres apprentissage.
Dans un BNN, les poids sont des variables aleatoires:
\[
w \sim p(w \mid \mathcal{D})
\]

### 16.2 Bayes
\[
p(w \mid \mathcal{D}) = \frac{p(\mathcal{D}\mid w)\,p(w)}{p(\mathcal{D})}
\]
- `p(w)`: prior (ce que tu crois avant les donnees),
- `p(D|w)`: vraisemblance,
- `p(w|D)`: posterior (apres donnees).

### 16.3 Prediction Bayesienne
La prediction finale integre l'incertitude sur les poids:
\[
p(y\mid x,\mathcal{D}) = \int p(y\mid x,w)\,p(w\mid \mathcal{D})\,dw
\]
Cette integrale est en general impossible a calculer exactement.

### 16.4 Approximation variationnelle
On remplace le posterior reel par une approximation `q_phi(w)` et on optimise:
\[
ELBO = \mathbb{E}_{q_\phi(w)}[\log p(\mathcal{D}\mid w)] - KL(q_\phi(w)\|p(w))
\]
Equivalent en minimisation:
\[
-ELBO \approx \mathcal{L}_{data} + \beta\cdot KL
\]
Donc:
- terme data = bien predire,
- terme KL = ne pas s'eloigner trop du prior.

### 16.5 Incertitude epistemique (BNN)
Si les predictions changent beaucoup quand on echantillonne `w`, alors incertitude epistemique elevee.

## 17. Theorie Evidential (EDL)

### 17.1 De logits a evidence
EDL produit une evidence par classe:
\[
e_k = Softplus(z_k),\quad e_k \ge 0
\]
puis:
\[
\alpha_k = e_k + 1
\]
Les `alpha` paramettrent une Dirichlet.

### 17.2 Proba moyenne predite
\[
\hat{p}_k = \frac{\alpha_k}{S},\quad S=\sum_{c=1}^{C}\alpha_c
\]
`S` est la "force totale d'evidence":
- grand `S`: prediction plus confiante,
- petit `S`: manque d'evidence.

### 17.3 Mesure simple d'incertitude EDL
\[
U_{evid}=\frac{C}{S}
\]
Plus `S` est petit, plus `U_evid` est grand.

### 17.4 Variance Dirichlet (idee)
La variance marginale de classe `k` est:
\[
Var[p_k] = \frac{\alpha_k(S-\alpha_k)}{S^2(S+1)}
\]
Donc l'incertitude depend a la fois de `alpha_k` et de `S`.

## 18. Pourquoi combiner BNN + EDL

### 18.1 Complementarite visee
- BNN: "je ne connais pas bien mes poids".
- EDL: "l'entree apporte peu d'evidence".

Le modele hybride veut capter les deux sources.

### 18.2 Risque d'antagonisme
Les deux mecanismes regularisent differemment:
- KL peut rendre le modele trop prudent,
- EDL peut aussi pousser a reduire l'evidence sur certains cas.

Si les poids de pertes sont mal regles, la combinaison peut nuire a certaines metriques.

### 18.3 Role du scheduling
Faire monter `lambda_kl` progressivement evite:
- un blocage precoce de l'apprentissage,
- une domination trop rapide du terme KL.

## 19. Decomposition de l'incertitude (vue info-theorie)

Soit `T` passes stochastiques (MC) et proba moyenne:
\[
\bar{p}(y\mid x)=\frac{1}{T}\sum_{t=1}^{T}p(y\mid x,w_t)
\]

### 19.1 Entropie predictive totale
\[
H[\bar{p}] = -\sum_c \bar{p}_c \log \bar{p}_c
\]

### 19.2 Aleatoric approx
\[
\mathbb{E}_{w}[H[p(y\mid x,w)]]
\]

### 19.3 Epistemic approx (mutual information)
\[
MI \approx H[\bar{p}] - \frac{1}{T}\sum_{t=1}^{T}H[p(y\mid x,w_t)]
\]
`MI` eleve = forte incertitude epistemique.

## 20. Calibration: theorie utile

### 20.1 ECE
On regroupe les predictions par bins de confiance:
\[
ECE=\sum_{m=1}^{M}\frac{|B_m|}{N}\left|acc(B_m)-conf(B_m)\right|
\]

Limite:
- depend du choix des bins,
- peut masquer des erreurs locales.

### 20.2 Brier score
\[
Brier=\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{C}(\hat{p}_{ic}-y_{ic})^2
\]
Il penalise la qualite globale des probabilites, pas seulement le top-1.

### 20.3 Pourquoi ECE et Brier peuvent diverger
Un modele peut:
- etre bon en moyenne quadratique (bon Brier),
- mais avoir des zones mal calibrees (ECE moins bon),
ou l'inverse.

Donc "meilleure calibration" depend de la facette mesuree.

## 21. OOD: theorie et limites

### 21.1 Score OOD simple
Souvent:
\[
s(x)=1-\max_c \hat{p}_c(x)
\]
Score haut = plus probable OOD.

### 21.2 AUROC
Probabilite qu'un OOD ait un score plus eleve qu'un ID.

### 21.3 AUPR
Important si OOD est minoritaire/majoritaire selon contexte.

### 21.4 TNR@TPR95
On fixe un seuil pour avoir TPR=95%, puis on regarde TNR.
Si ID et OOD se chevauchent beaucoup, TNR@TPR95 chute vite.

### 21.5 OOD classe exclue vs vrai shift clinique
Dans ton projet:
- OOD = classe `Q` jamais vue.

Mais en clinique, il existe aussi:
- bruit de capteur,
- changement population,
- derive protocole,
- artefacts d'acquisition.

Donc un bon resultat en classe exclue ne garantit pas un bon resultat sur tous les shifts reels.

## 22. Statistiques multi-seed (rigueur)

### 22.1 Pourquoi mean +- std
Tu reportes:
\[
\mu = \frac{1}{K}\sum_{k=1}^{K}x_k,\quad
\sigma = \sqrt{\frac{1}{K-1}\sum_{k=1}^{K}(x_k-\mu)^2}
\]
avec `K` seeds.

### 22.2 Delta apparie
Pour comparer hybrid vs baseline sur chaque seed:
\[
d_k = x_k^{hybrid} - x_k^{base}
\]
Puis on etudie `mean(d)` et `std(d)`.

### 22.3 IC95 (approx t)
\[
IC95 = \bar{d} \pm t_{0.975,K-1}\frac{s_d}{\sqrt{K}}
\]
Si IC contient 0, l'avantage n'est pas fermement etabli.

### 22.4 Point important avec 5 seeds
`K=5` est mieux que 1, mais reste limite:
- IC souvent large,
- sensibilite forte a un seed defavorable.

## 23. Classes desequilibrees: impact theorique

### 23.1 Pourquoi accuracy peut tromper
Si une classe majoritaire domine, accuracy peut etre haute meme si classes rares sont mal detectees.

### 23.2 Pourquoi F1-macro est utile
Chaque classe a le meme poids dans la moyenne.
Donc les classes rares influencent davantage la note finale.

### 23.3 Cas classe F tres rare
Avec tres peu d'exemples, les metriques par classe deviennent instables.
Conclusion: eviter les claims forts sur cette classe seule.

## 24. Lecture scientifique correcte des resultats

Checklist rapide avant une conclusion:
1. Regarder la moyenne ET la variance.
2. Verifier si l'IC95 inclut 0 pour les deltas.
3. Verifier coherence entre metriques (ECE vs Brier vs AURC).
4. Regarder classes minoritaires, pas seulement score global.
5. Limiter la portee des claims au protocole OOD teste.

Si tu appliques cette checklist, ton interpretation devient beaucoup plus solide pour un article scientifique.
