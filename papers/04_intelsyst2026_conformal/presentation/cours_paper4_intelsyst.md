# Cours de maîtrise — « Conformal Evidential Deep Learning » (INTELSYST 2026, papier 59)

*Support d'étude personnel. Objectif : comprendre la prédiction conforme à partir de zéro,
connaître chaque chiffre, et savoir défendre la limite la plus sévère de l'article.*

- **Contexte** — INTELSYST 2026, Fès (Maroc), 22–24 octobre 2026, **présentation en ligne**.
  Publication Springer.
- **Auteurs** — Ibrahima Sy, Ndeye Fatou Ngom, Cheikh H. T. Cherif Ndiaye, Alassane Mbaye,
  Papa Guirane Ndiaye, Bamba Diop, répartis sur quatre institutions : ISI Dakar, École
  Polytechnique de Thiès, UCAD et l'Hôpital Général Idrissa Pouye.
- **Financement** — projet FIRST SIPREC-SEN, Ministère de l'Enseignement Supérieur, de la
  Recherche et de l'Innovation du Sénégal.
- **Sources** — `papers/04_intelsyst2026_conformal/camera_ready/paperid59.tex`
  (version déposée) et les manifests `data/mitdb/` pour le découpage, recompté.
- **Durée de l'exposé** — à confirmer auprès des organisateurs. Le plan de la partie V est
  calibré pour 15 min + 5 min de questions, avec une variante 10 min.

## Comment utiliser ce document

- **Commence par la partie I**, le dictionnaire : chaque mot technique y est expliqué en
  français simple. Sa section A.3 contient le vocabulaire propre à cet article, qui est
  entièrement nouveau pour la plupart des auditeurs comme pour toi.
- **Lis la section sur la prédiction conforme trois fois.** C'est le seul concept vraiment
  neuf de l'exposé, et toutes les questions en découleront.
- **Refais à la main les trois dérivations marquées ✍️.**
- **Apprends par cœur les dix chiffres** de la section 0.2.
- **Travaille en priorité la section sur la couverture par classe** : c'est la question qui
  peut te mettre en difficulté, et l'article y répond déjà, ce qui est ta force.
- **La veille, relis seulement** : la section 0, la couverture par classe, la banque de
  questions et « ce qu'il ne faut jamais dire ».

## Plan du cours

| Partie | Contenu | À quoi ça sert |
|---|---|---|
| **I** | Dictionnaire de tous les mots techniques | comprendre chaque terme employé |
| **II** | L'essentiel en une page | le message et les chiffres |
| **III** | Lecture guidée de l'article, section par section | savoir ce que dit chaque page |
| **IV** | Le cours détaillé, concept par concept | maîtriser le fond |
| **V** | Préparation de l'exposé | questions, plan minuté, auto-test |

---

# PARTIE I — Dictionnaire

# §A — Tous les mots techniques en français simple

## A.1 Les mots de l'apprentissage automatique

- **Modèle** — un programme qui apprend à partir d'exemples au lieu d'être écrit règle par
  règle. On lui montre des milliers de battements déjà étiquetés par des médecins, et il en
  déduit comment traiter les suivants.
- **Classifieur** — un modèle qui range chaque entrée dans une catégorie : ici N, S, V, F ou Q.
- **Étiquette** (*label*) — la bonne réponse fournie par le cardiologue pour un battement.
- **Apprentissage supervisé** — l'apprentissage à partir d'exemples accompagnés de la bonne
  réponse.
- **Réseau de neurones** — un modèle fait de couches de calculs simples empilées, chacune
  transformant les nombres reçus avant de les passer à la suivante.
- **Poids** (*weights*) — les nombres internes du réseau, ajustés pendant l'entraînement. Dire
  qu'un réseau « apprend » signifie exactement qu'il trouve les bonnes valeurs de ses poids.
- **Backbone** (« colonne vertébrale ») — la partie du réseau qui extrait les caractéristiques
  utiles du signal, avant la partie qui décide. Ici, c'est un CNN 1-D volontairement banal.
- **CNN** (réseau de neurones convolutif) — un réseau spécialisé dans les signaux et les
  images. Au lieu de regarder tout le signal d'un coup, il fait glisser de petits **filtres**
  le long du tracé pour détecter des motifs locaux, comme un pic ou une pente. Le « 1-D »
  signifie que l'ECG est un signal à une seule dimension, le temps, contrairement à une image
  qui en a deux.
- **Convolution** — l'opération de base du CNN : faire glisser un petit filtre le long du
  signal et noter, à chaque position, à quel point le motif recherché est présent. Image : une
  loupe qu'on promène le long du tracé.
- **Filtre / canal** — un détecteur de motif appris automatiquement. Nos blocs en contiennent
  de 32 à 256, donc le réseau apprend jusqu'à 256 motifs différents par étage.
- **BatchNorm** (normalisation par lot) — une opération qui recentre et remet à l'échelle les
  nombres entre deux couches, ce qui stabilise et accélère beaucoup l'entraînement.
- **ReLU** — une fonction appliquée après chaque couche : elle garde les nombres positifs et
  remplace les négatifs par zéro. Sans elle, empiler des couches ne servirait à rien.
- **Dropout** — pendant l'entraînement, on éteint au hasard une fraction des neurones à chaque
  passage, ce qui force le réseau à ne pas dépendre d'un seul détail et limite le
  surapprentissage.
- **Global average pooling** — à la fin du CNN, on remplace chaque canal par sa valeur moyenne
  sur tout le signal, ce qui résume l'information en un petit vecteur quelle que soit la
  longueur d'entrée.
- **Logit** — le nombre brut produit par la dernière couche, avant transformation en
  probabilité. Il peut être négatif.
- **Softmax** — la fonction qui transforme les logits en probabilités, en les rendant positifs
  et en les forçant à **sommer à 1**.
- **Fonction de perte** (*loss*) — la mesure de l'erreur sur un exemple ; tout l'entraînement
  consiste à la minimiser.
- **Gradient et descente de gradient** — le gradient indique dans quelle direction modifier
  chaque poids pour réduire l'erreur, et la descente consiste à faire des milliers de petits
  pas dans cette direction. Image : descendre une colline en suivant la pente.
- **Époque** (*epoch*) — un passage complet sur toutes les données d'entraînement.
- **Warmup** (échauffement) — on démarre avec un taux d'apprentissage très faible qu'on
  augmente progressivement, ce qui évite de déstabiliser le réseau dans ses premiers pas.
- **Recuit cosinus** (*cosine annealing*) — ensuite, on fait **redescendre** le taux
  d'apprentissage en suivant une courbe en cosinus : de grands pas au début pour explorer, de
  petits pas à la fin pour se poser précisément.
- **Recuit KL** (*KL annealing*) — la même idée appliquée au terme de régularisation : on
  l'introduit progressivement au lieu de l'imposer dès le début.
- **WeightedRandomSampler** (échantillonnage pondéré) — pendant l'entraînement, on tire les
  exemples rares **plus souvent** que les fréquents, pour compenser le déséquilibre entre
  classes. Sans cela, le réseau ne verrait presque jamais de battements S.
- **Déséquilibre de classes** — quand une catégorie domine : ici la classe N représente 95 %
  des battements de test.
- **Surapprentissage** (*overfitting*) — quand le modèle apprend par cœur au lieu de
  généraliser : excellent à l'entraînement, mauvais sur des données nouvelles.
- **Graine aléatoire** (*seed*) — un nombre qui fixe le hasard du programme. Changer de graine
  change le résultat, d'où la répétition sur **cinq graines** et la publication de
  l'écart-type.
- **Écart-type** — la mesure de dispersion. « 98,5 ± 0,4 » signifie une moyenne de 98,5 sur
  les cinq graines, avec une variation typique de 0,4. Un grand écart-type signale un résultat
  instable.
- **Post-hoc** — « après coup ». Une méthode post-hoc s'applique à un modèle **déjà entraîné**,
  sans y toucher ni le réentraîner. C'est un argument central de l'article.
- **Agnostique au backbone** (*model-agnostic*) — qui fonctionne avec n'importe quelle
  architecture, sans rien supposer d'elle.
- **Ablation** — une expérience où l'on remplace ou retire un composant pour mesurer ce qu'il
  apportait. Ici : remplacer la tête évidentielle par un softmax, tout le reste étant
  identique.
- **Fuite de données** (*data leakage*) — quand une information du test se retrouve dans
  l'entraînement, ce qui gonfle artificiellement les scores. La fuite classique en ECG consiste
  à avoir **le même patient** des deux côtés.
- **Patient-disjoint** (inter-patient) — un découpage où aucun patient n'apparaît dans deux
  partitions. Le nôtre : 29 / 8 / 11 enregistrements.

## A.2 Les mots de l'incertitude

- **Calibration** — l'accord entre la confiance annoncée et la réussite réelle. Un modèle bien
  calibré qui annonce « 80 % » a raison 80 fois sur 100. Les réseaux profonds sont **mal
  calibrés** : ils annoncent 0,99 et se trompent bien plus souvent qu'une fois sur cent.
- **Sur-confiance** — annoncer une certitude élevée à tort ; c'est le défaut dangereux en
  médecine.
- **Incertitude aléatoire** — l'ambiguïté intrinsèque de la donnée, comme le bruit ou un cas
  réellement limite. Elle est irréductible, même avec plus de données.
- **Incertitude épistémique** — l'ignorance du modèle par manque d'exemples, réductible par
  l'apprentissage. Le mot vient du grec *epistēmē*, la connaissance.
- **Score heuristique** — un score qui **classe** correctement les entrées de la plus sûre à
  la moins sûre, mais sans signification chiffrée garantie. C'est ce que produisent toutes les
  méthodes d'incertitude classiques, et c'est précisément ce que la prédiction conforme
  remplace.
- **Simplexe** — l'ensemble de tous les vecteurs de probabilités possibles. Avec trois classes,
  c'est un triangle. Le softmax désigne **un point** du triangle, l'évidentiel décrit une
  **zone**.
- **Distribution de Dirichlet** — une distribution **sur le simplexe**, c'est-à-dire une
  distribution de probabilité sur les répartitions de probabilité. Elle permet de dire « je
  penche pour N, et voici ma marge d'hésitation sur cette répartition elle-même ».
- **Évidence** (*evidence*) — la quantité de preuve accumulée en faveur d'une classe ; zéro
  preuve signifie ignorance totale.
- **Paramètres de concentration ($\alpha$)** — les nombres décrivant la Dirichlet. Plus ils
  sont grands, plus le modèle est sûr. Ici $\alpha = \text{preuve} + 1$.
- **Softplus** — la fonction $\log(1+e^z)$, qui transforme n'importe quel nombre en un nombre
  strictement positif, de façon lisse. On l'utilise parce qu'une preuve ne peut pas être
  négative.
- **EDL** (*Evidential Deep Learning*, apprentissage profond évidentiel) — l'approche qui fait
  produire au réseau une quantité de preuve plutôt que des probabilités directes.
- **MC Dropout** — une méthode d'incertitude : on garde le dropout actif au moment de prédire
  et on répète $T$ fois ; si les réponses varient, le modèle est incertain. Coûteux, car il
  faut $T$ passages.
- **Deep ensemble** — on entraîne $M$ modèles séparément et on moyenne. Très performant, mais
  coûte $M$ fois plus cher à l'entraînement **et** à l'usage.
- **Passe avant** (*forward pass*) — un calcul complet du réseau, de l'entrée à la sortie. Le
  nombre de passes nécessaires détermine le coût, et notre méthode n'en demande qu'**une
  seule**.

## A.3 Les mots de la prédiction conforme ⭐

- **Prédiction conforme** (*conformal prediction*) — une procédure mathématique qui transforme
  n'importe quel score en **ensembles de prédiction** assortis d'une garantie chiffrée. Au lieu
  de répondre « V », elle répond « {N, V} » en garantissant que la bonne réponse s'y trouve
  dans 95 % des cas.
- **Ensemble de prédiction** (*prediction set*) — la sortie de la méthode : une **liste de
  classes** plutôt qu'une classe unique. ⚠️ À ne jamais confondre avec les *deep ensembles*,
  qui n'ont rien à voir : dis toujours « ensemble **de prédiction** ».
- **Cardinalité ou taille d'ensemble** — le nombre de classes dans l'ensemble : 1 signifie que
  le modèle est sûr, 3 qu'il hésite entre trois possibilités. C'est cette taille qui devient
  notre signal de triage.
- **Couverture** (*coverage*) — la proportion de cas où l'ensemble contient réellement la bonne
  réponse. ⚠️ **Couverture et exactitude ne sont pas la même chose** : un ensemble de deux
  classes qui contient la bonne réponse « couvre » correctement, même s'il n'a pas tranché.
  C'est la confusion la plus grave à éviter en séance.
- **Couverture cible** — le niveau demandé à l'avance, par exemple 95 %.
- **Couverture empirique** — le niveau réellement observé sur les données, soit 98,5 % chez
  nous.
- **Taux d'erreur toléré ($\alpha$)** — le complément de la cible : pour 95 % de couverture,
  $\alpha = 0{,}05$. ⚠️ Ce $\alpha$ n'a **rien à voir** avec les $\alpha$ de la Dirichlet ;
  même lettre, deux sens, et sache le préciser si on te le demande.
- **Score de non-conformité** — une mesure de « à quel point cette étiquette est inhabituelle
  pour cette entrée », où grand signifie peu plausible. Exemple simple : $1 - \hat p_y$.
- **Jeu de calibration** — un lot de données **jamais vu pendant l'entraînement**, qui sert à
  régler le seuil. Ici, c'est notre jeu de validation, soit 8 patients.
- **Quantile** — la valeur qui coupe une série de nombres selon une proportion donnée. Le
  quantile à 95 % est le nombre au-dessous duquel se trouvent 95 % des valeurs. Image : la note
  qu'il faut dépasser pour être dans les 5 % meilleurs d'une classe.
- **Seuil $\hat q$** — le quantile calculé sur le jeu de calibration. Toute classe dont le
  score ne le dépasse pas entre dans l'ensemble de prédiction.
- **Correction de taille finie** — le $\lceil (n+1)(1-\alpha)\rceil / n$ : on vise un tout
  petit peu au-dessus de la cible, parce qu'on ne dispose que d'un nombre fini de points de
  calibration. C'est l'une des raisons de notre sur-couverture.
- **Échangeabilité** (*exchangeability*) — l'hypothèse selon laquelle l'ordre des observations
  n'a pas d'importance statistique, autrement dit que le point de test est « du même genre »
  que les points de calibration. C'est **la seule hypothèse** de la méthode, et elle est plus
  faible que l'hypothèse habituelle d'indépendance.
- **Sans hypothèse de distribution** (*distribution-free*) — la garantie ne suppose rien sur la
  loi des données et tient quelle que soit leur forme réelle.
- **Validité** — la couverture promise est-elle atteinte ? C'est une propriété **de la
  procédure**, acquise même avec un mauvais score.
- **Efficacité** — les ensembles sont-ils petits ? C'est une propriété **du score**
  sous-jacent. ⚠️ Cette distinction validité/efficacité est le cœur de l'argument : comme la
  validité est acquise d'office, la seule marge de progrès est l'efficacité, d'où l'intérêt
  d'un meilleur score.
- **APS** (*Adaptive Prediction Sets*) — une façon de construire les ensembles : on empile les
  classes par probabilité décroissante jusqu'à atteindre le seuil, si bien que les ensembles
  grossissent naturellement sur les cas ambigus. Son défaut est que la queue bruitée des
  probabilités crée parfois des ensembles trop grands.
- **RAPS** (*Regularised APS*) — même principe, mais on **pénalise** l'ajout des classes mal
  classées, ce qui donne des ensembles plus compacts à garantie inchangée. C'est notre choix
  par défaut.
- **Randomisation / bris d'égalité** — une petite dose de hasard ajoutée pour obtenir la
  couverture exacte plutôt que légèrement supérieure.
- **Couverture marginale** — la garantie **moyennée sur toute la population** de test. C'est ce
  que nous obtenons.
- **Couverture conditionnelle (par classe)** — la garantie **pour chaque classe prise
  séparément**. ⚠️ Nous ne l'avons pas, et c'est la limite centrale de l'article : la moyenne
  peut être excellente pendant qu'une classe rare est très mal couverte.
- **Mondrian (calibration conditionnelle par classe)** — la variante qui calcule **un seuil par
  classe** au lieu d'un seuil global. Elle répare l'inégalité, mais fait exploser la taille des
  ensembles et le taux d'escalade. Le nom vient du peintre Piet Mondrian, dont les tableaux
  sont découpés en cases : on découpe l'espace en cases et on calibre chaque case à part.
- **Escalade ou renvoi** (*deferral*) — le fait de transmettre un cas à un cardiologue au lieu
  de trancher automatiquement. Le taux d'escalade mesure la charge de travail humaine
  engendrée.
- **Abstention** — le cas extrême où l'ensemble contient toutes les classes, donc n'apporte
  aucune information. Chez nous, ce taux est de 0 %.
- **Accuracy sélective** — l'exactitude sur les seuls cas que le système traite tout seul,
  c'est-à-dire la qualité de ce qu'il fait sans aide.
- **Singleton** — un ensemble à un seul élément, donc le cas favorable où le système tranche.
- **OOD** (*out-of-distribution*, hors distribution) — une entrée qui ne ressemble à rien de
  connu. Ici, les battements de classe Q, exclus de l'entraînement.
- **ID** (*in-distribution*) — une entrée du même type que celles de l'entraînement.
- **Déplacement de classe nouvelle** (*novel-class shift*) — le type de changement que nous
  testons : une **catégorie** jamais vue apparaît, mais tout le reste — patients, appareil,
  dérivations — reste inchangé.
- **Déplacement de covariables** (*covariate shift*) — l'autre type, celui qui domine en
  conditions réelles : les électrodes sont placées autrement, l'appareil change, le patient
  bouge, la population est différente. **Nous ne le testons pas**, et il faut le dire.
- **Contrôle du risque** — une extension de la garantie à un coût clinique plutôt qu'à une
  simple erreur de classement.

---

# PARTIE II — L'essentiel

# §0 — La colonne vertébrale

## 0.1 Le message, en quatre points

- **Le problème** — les classifieurs d'ECG produisent des scores de confiance **sans aucune
  garantie** : un 0,99 de softmax ne veut pas dire 99 % de chances d'avoir raison, et sans
  énoncé formel de fiabilité, un clinicien ne peut pas savoir quand faire confiance.
- **La solution** — la prédiction conforme fournit cette garantie : au lieu d'une classe
  unique, elle rend un **ensemble** de classes qui contient la vraie réponse avec une
  probabilité choisie d'avance, sans hypothèse ni sur le modèle ni sur la distribution des
  données.
- **L'idée propre à l'article** — la **taille de l'ensemble** devient un signal de triage
  directement exploitable : un singleton déclenche le classement automatique, plusieurs classes
  déclenchent l'escalade vers le cardiologue, et un ensemble complet déclenche l'abstention.
- **L'argument de déploiement** — tout s'applique **après l'entraînement**, sur n'importe quel
  réseau, **sans coût d'inférence supplémentaire**, donc sur un appareil contraint.
- **La phrase à dire si on te coupe après trente secondes** — « Nous remplaçons un score de
  confiance heuristique par une garantie de couverture formelle, et nous transformons la taille
  de l'ensemble prédit en décision clinique de triage, sans réentraînement ni surcoût. »

## 0.2 Les dix chiffres à connaître par cœur

| # | Grandeur | Valeur | Pourquoi tu dois la connaître |
|---|---|---|---|
| 1 | Couverture empirique (cible 95 %) | **98,5 %** | la garantie est tenue |
| 2 | Taille moyenne d'ensemble (ID) | **1,14** | l'efficacité : presque toujours un singleton |
| 3 | Taux d'escalade ID | **11,1 %** | la charge de travail du cardiologue |
| 4 | Taux d'escalade OOD | **40,8 %** | le comportement de sécurité voulu |
| 5 | Taille d'ensemble OOD | **1,58** | les ensembles grossissent sur l'inconnu |
| 6 | Accuracy sélective | **98,9 %** | sur ce que le système traite seul |
| 7 | Abstention totale | **0,0 %** | aucun cas n'est totalement non informatif |
| 8 | Ablation : softmax vs évidentiel | **1,25 / 1,14** et **22,5 % / 11,1 %** | l'apport de la tête EDL |
| 9 | **Couverture classe S** | **0,266 ± 0,198** | ⚠️ **la limite la plus sévère** |
| 10 | Mondrian : prix de la réparation | **1,14 → 2,10** et **11,1 % → 89,6 %** | pourquoi on ne l'applique pas |

- **Deux nombres de contexte à retenir aussi** — le découpage se fait sur **29 / 8 / 11**
  enregistrements disjoints, et la classe **N représente 95 %** des battements de test, ce qui
  explique à lui seul le problème de la couverture par classe.

---

# PARTIE III — Lecture guidée de l'article

# §B — L'article, section par section

## B.0 La carte de l'article

- **La structure d'ensemble** — cinq sections, trois tableaux, deux figures, dix pages :
  - *1. Introduction* — le besoin : une garantie, pas un score.
  - *2. Related Work* — trois familles de travaux, et un trou à trois branches.
  - *3. Methods* — le classifieur, le conforme, la règle de triage, les métriques.
  - *4. Results* — la garantie tient, puis l'ablation, puis la limite par classe.
  - *5. Conclusion* — post-hoc, gratuit, agnostique au backbone.
- **La logique d'ensemble, en une phrase** — l'article ne propose pas un meilleur classifieur,
  il propose une **couche de garantie** posée sur n'importe quel classifieur, et montre que le
  choix du score sous-jacent, lui, change l'utilité clinique.

## B.1 Le titre, les auteurs, le résumé

- **Le titre** — *Conformal Evidential Deep Learning for Guaranteed-Coverage ECG Arrhythmia
  Triage in Low-Resource Settings*. Chaque morceau est un engagement :
  - *Conformal* annonce la garantie formelle.
  - *Evidential* annonce le score qui l'alimente.
  - *Guaranteed-Coverage* annonce le résultat : une couverture démontrée, pas espérée.
  - *Triage* annonce la finalité : une décision, pas une statistique.
  - *Low-Resource Settings* annonce le contexte, et la contrainte de coût qui en découle.
- **Les auteurs** — six, sur quatre institutions, dont **l'Hôpital Général Idrissa Pouye**.
  ⚠️ La présence de cliniciens est un argument : mentionne-la, elle crédibilise la lecture
  clinique du travail.
- **Le résumé, phrase par phrase** :
  - *Phrase 1* — les classifieurs ECG profonds sont exacts mais produisent des scores mal
    calibrés, sans garantie qu'une prédiction soit digne de confiance.
  - *Phrase 2* — c'est une **barrière de sécurité** en contexte peu doté, où le système doit
    renvoyer les cas ambigus vers un cardiologue rare.
  - *Phrase 3* — la proposition : une tête évidentielle fournit la preuve par classe, et la
    prédiction conforme par découpage la convertit en ensembles couvrant la vraie classe avec
    une probabilité fixée, quels que soient le modèle et la distribution.
  - *Phrase 4* — la règle de triage à trois niveaux.
  - *Phrase 5* — les chiffres : couverture 98,5 % pour une cible de 95 %, taille moyenne 1,14,
    escalade 40,8 % sur l'OOD.
  - *Phrase 6* — l'argument de déploiement : appliqué après l'entraînement, compatible avec
    n'importe quel backbone, donc aucun coût d'inférence ajouté et aucun réentraînement.

## B.2 Section 1 — Introduction

- **Ce qu'elle dit** — l'ECG automatisé peut étendre les soins cardiaques là où les
  cardiologues manquent, à condition d'agir comme un **filtre de tri**. L'obstacle est qu'un
  score softmax de 0,99 ne signifie pas 99 % de chances d'avoir raison, et que la confiance
  peut rester élevée loin de la distribution d'entraînement.
- **Le pivot de l'argumentation, à citer** — les méthodes d'incertitude existantes produisent
  des scores **eux-mêmes heuristiques** : ils indiquent une confiance *relative* sans taux
  d'erreur garanti. Ce dont un système clinique a besoin, c'est d'un énoncé de la forme « le
  vrai diagnostic est dans cet ensemble avec 95 % de probabilité ».
- **Les quatre contributions annoncées**, qui sont la réponse à « qu'apportez-vous ? » :
  - un cadre conforme évidentiel attachant une garantie de couverture choisie à **n'importe
    quel** classifieur ECG, post-hoc et sans réentraînement ;
  - une **règle de triage par taille d'ensemble** transformant cette garantie en décision
    actionnable ;
  - une évaluation sur MIT-BIH en découpage **patient-disjoint** montrant que la garantie
    tient, que les ensembles sont compacts et que l'OOD déclenche un renvoi systématique ;
  - une **ablation** montrant que la tête évidentielle produit des ensembles plus informatifs
    qu'un softmax entraîné à l'identique.

## B.3 Section 2 — État de l'art

- **Sous-section 2.1, quantification de l'incertitude pour l'ECG** — les CNN atteignent un
  niveau proche du cardiologue, mais leur fiabilité repose sur deux hypothèses rarement
  vraies : que les battements de test ressemblent à l'entraînement, et que les probabilités
  sont calibrées. Quatre familles de remèdes sont recensées, chacune avec son compromis :
  - *Bayésien et MC Dropout* — demandent $T$ passes et ne fournissent aucune borne d'erreur.
  - *Ensembles profonds* — la meilleure référence empirique, mais à $M$ fois le coût, ce qui
    est prohibitif en embarqué.
  - *Calibration post-hoc* — bon marché et post-hoc comme notre couche, mais elle ne fait que
    rééchelonner les confiances sans borner l'erreur d'une prédiction donnée.
  - *Évidentiel et prior networks* — obtiennent un signal épistémique **en une passe**, qui est
    exactement la propriété que nous exploitons.
  - *Leur limite commune* — l'incertitude obtenue est **relative** : le seuil est choisi
    empiriquement et ne dit rien sur la fréquence des erreurs.
- **Sous-section 2.2, principes et variantes de la prédiction conforme** — elle introduit le
  cadre de Vovk et la distinction **validité / efficacité**, qui est la charnière de tout
  l'article : la validité est une propriété de la procédure, l'efficacité une propriété du
  score, « c'est pourquoi le choix de la source du score importe ».
  - *Les variantes* — le score naïf $1-\hat p_y$, valide mais peu adaptatif ; APS ; puis RAPS,
    qui est notre choix.
  - *Les trois pistes sur les limites de la garantie marginale*, chacune écartée **avec sa
    raison** : Mondrian demande assez de points par classe, ce que les classes AAMI rares ne
    fournissent pas ; la CP sous déplacement de covariables suppose ce déplacement estimable,
    ce qui n'est pas notre cas ; le contrôle conforme du risque étend la garantie à un coût
    clinique.
- **Sous-section 2.3, la CP en IA médicale et en ECG** — elle cite les précédents cliniques :
  - *Olsson et al.* en pathologie prostatique réduisent les erreurs de 2 % à 0,1 % en signalant
    22 % des cas comme non fiables, ce qui est **exactement le compromis sécurité/charge de
    travail qui motive notre règle** ;
  - *Lu et al.* en radiologie construisent des ensembles ordinaux ;
  - *Folgado et al.* montrent que des cliniciens lisent les ensembles de prédiction comme un
    conseil exploitable.
  - *Le constat critique* — dans ces travaux, le score conformalisé est presque toujours un
    softmax, l'ensemble sert de simple drapeau binaire, et l'évaluation sépare rarement
    l'ambiguïté en distribution de la vraie nouveauté.
- **Sous-section 2.4, le trou de recherche et le tableau 1** — le tableau compare les approches
  selon quatre axes : type de garantie, nombre de passes, caractère post-hoc, sortie clinique.
  Notre ligne est la seule à combiner couverture marginale, une seule passe, caractère post-hoc
  et sortie à trois niveaux.
  - ⚠️ *Deux limites de portée sont annoncées dès cette section* — le backbone n'est
    délibérément pas une contribution, et la garantie est **marginale, pas conditionnelle par
    classe**. L'article prévient avant de démontrer, et c'est ce qui rend la section 4.5
    crédible.

## B.4 Section 3 — Méthodes

- **Figure 1, le pipeline** — battement → CNN 1-D → tête EDL → conforme par découpage, le seuil
  venant du jeu de calibration par une flèche pointillée → ensemble $C(x)$ → les trois actions.
  **C'est la figure à montrer à l'oral**, car elle contient tout l'article.
- **Sous-section 3.1, classifieur de base générique** — quatre blocs convolutifs
  (Conv → BatchNorm → ReLU, de 32 à 256 canaux), dropout, *global average pooling*, puis la tête
  EDL.
  - *La justification explicite* — le backbone n'est pas une contribution : la prédiction
    conforme s'applique à n'importe quel classifieur, et une base neutre montre que les
    garanties viennent du cadre.
  - *L'entraînement* — `WeightedRandomSampler`, warmup puis recuit cosinus, perte évidentielle
    avec recuit KL, et cinq graines. Le softmax de l'ablation utilise **le même backbone et le
    même calendrier**, avec une entropie croisée.
- **Sous-section 3.2, prédiction conforme par découpage** — le cœur formel, en deux équations :
  la construction $C(x) = \{k : s(x,k) \le \hat q\}$ et la garantie
  $\mathbb{P}(y \in C(x)) \ge 1-\alpha$, avec le quantile $\lceil (n+1)(1-\alpha)\rceil/n$ et
  l'échangeabilité pour seule hypothèse. **Sache écrire ces deux équations au tableau.**
- **Sous-section 3.3, règle de triage par taille d'ensemble** — le petit tableau à trois lignes
  qui transforme la statistique en politique de sécurité.
- **Sous-section 3.4, métriques d'évaluation** — couverture empirique, taille moyenne, taux
  d'escalade, taux d'abstention totale, accuracy sélective, avec une répartition annoncée : les
  trois premières quantifient la fiabilité en distribution, les deux dernières la sécurité sous
  déplacement.

## B.5 Section 4 — Résultats et discussion

| Sous-section | Contenu | Le point à retenir |
|---|---|---|
| 4.1 Protocole | MIT-BIH, AAMI, Q en OOD, **patient-disjoint 29/8/11**, validation = calibration, 5 graines | le patient-disjoint **soutient l'échangeabilité** |
| 4.2 Performance + **Tab. 2** + **Fig. 2** | couverture, taille, escalade, accuracy sélective | la garantie tient ; sets compacts ; 40,8 % contre 11,1 % |
| 4.3 Ablation + **Tab. 3** | évidentiel contre softmax, tout le reste identique | 1,14 contre 1,25 : le sur-renvoi est **divisé par deux** |
| 4.4 Utilité clinique | la politique en un chiffre | ~89 % traités seuls à 98,9 % d'exactitude |
| 4.5 Discussion | trois affirmations, puis **deux paragraphes d'autocritique** | la partie la plus importante à préparer |

- **Les trois affirmations soutenues** — la garantie tient empiriquement à tous les niveaux,
  avec la légère sur-couverture attendue d'une calibration finie ; la taille d'ensemble est un
  signal de triage informatif, puisqu'un seul seuil produit à la fois des ensembles compacts en
  distribution et un renvoi systématique hors distribution ; à couverture égale, la tête
  évidentielle divise par deux le sur-renvoi d'un softmax identique.
- **Premier paragraphe d'autocritique, « la couverture marginale n'est pas la couverture par
  classe »** — l'audit par classe donne 1,000 sur N, 0,919 sur V, **0,266 sur S**, et 0,831 pour
  le pire des onze patients. Mondrian remonte la pire classe à 0,948, mais la taille passe de
  1,14 à 2,10 et l'escalade de 11,1 % à 89,6 %. La conclusion est forte et il faut la citer :
  *la validité conditionnelle est une exigence sur l'exactitude du modèle de base sur les
  classes minoritaires, pas quelque chose qu'un emballage post-hoc peut fournir.*
- **Second paragraphe d'autocritique, « portée du protocole hors distribution »** — retirer la
  classe Q mesure un déplacement **sémantique** à patients, dérivations et matériel constants.
  La conséquence la plus subtile est que l'échangeabilité, et donc la garantie, **ne sont pas
  revendiquées sur le jeu OOD**, ce qui explique pourquoi la case couverture y est **vide**.

## B.6 Section 5 — Conclusion

- **Ce qu'elle reprend** — les quatre chiffres (98,5 %, 1,14, 40,8 %, et l'avantage de la tête
  évidentielle), puis l'argument de déploiement : post-hoc, agnostique au backbone, gratuit à
  l'inférence, donc adapté aux contextes peu dotés.
- **Les perspectives annoncées** — des jeux externes comme PTB-XL, des déplacements réalistes,
  et des garanties conditionnelles par classe.
- **Les remerciements** — projet FIRST SIPREC-SEN, financé par le ministère sénégalais. ⚠️ À
  citer à l'oral : c'est un financement public national, et le mentionner est une courtoisie
  attendue.

---

# PARTIE IV — Le cours détaillé

# §1 — Les bases, en partant de rien

## 1.1 ECG, battements, MIT-BIH

- **Le principe physique** — le cœur se contracte sous l'effet d'une impulsion électrique, et
  cette impulsion se propage dans tout le corps, **c'est-à-dire** que le corps conduit
  l'électricité, si bien qu'on peut la capter à la surface de la peau. Le tracé de cette tension
  au cours du temps est l'électrocardiogramme.
- **La forme d'un battement normal** — une onde P, **c'est-à-dire** la contraction des cavités du
  haut ; un complexe QRS étroit, **c'est-à-dire** la contraction des ventricules, le grand pic
  qu'on compte pour le pouls ; puis une onde T, **c'est-à-dire** le relâchement. Une arythmie
  déforme cette signature.
- **Un exemple de déformation, pour fixer les idées** — un battement ventriculaire naît dans le
  bas du cœur au lieu du haut, l'impulsion emprunte donc un chemin plus lent, et le QRS devient
  **large et déformé** au lieu d'être étroit.
- **La base de référence** — MIT-BIH : 48 enregistrements d'une demi-heure, chaque battement
  annoté par des cardiologues, **c'est-à-dire** qu'un médecin a étiqueté un par un des dizaines
  de milliers de battements. Chaque battement découpé devient un exemple à classer.
- **Les classes AAMI** — les annotations sont regroupées en cinq catégories : N (normal), S
  (supraventriculaire), V (ventriculaire), F (fusion), Q (stimulé ou inclassable).
- ⚠️ **Le fait qui explique à lui seul la limite centrale de l'article** — **la classe N
  représente 95 % des battements de test**. *Autrement dit* : sur 100 battements, 95 sont
  normaux, et les cinq autres se partagent toutes les anomalies. Retiens ce chiffre, tout le §8
  en découle.

## 1.2 Le découpage par patient

- **Ce qu'il est** — 29 enregistrements pour l'entraînement, 8 pour la validation, 11 pour le
  test, **sans aucun chevauchement de patients**, **c'est-à-dire** qu'aucun patient n'apparaît
  dans deux partitions à la fois. Je l'ai recompté sur les manifests.
- **Première raison, la validité clinique** — deux battements d'un même patient se ressemblent
  fortement, **c'est-à-dire** que chaque cœur a une signature propre, un peu comme une écriture
  manuscrite. *Si le même patient était des deux côtés*, le modèle apprendrait à reconnaître le
  patient plutôt que la maladie, exactement comme un élève qui réviserait sur les sujets exacts
  de l'examen : sa note mesurerait sa mémoire, pas sa compréhension.
- **Seconde raison, spécifique à cet article et plus subtile** — la prédiction conforme exige
  l'**échangeabilité** entre le jeu de calibration et le jeu de test, **c'est-à-dire** que les
  battements sur lesquels on règle le seuil doivent être « du même genre » que ceux sur lesquels
  on l'appliquera. *Si un patient était des deux côtés*, les deux jeux ne seraient plus
  indépendants et **la garantie mathématique tomberait**. Le découpage par patient n'est donc pas
  seulement une bonne pratique ici : **c'est une condition de validité du théorème**. Fais ce
  lien à l'oral, il montre que tu as compris la mécanique.
- **Le point à retenir sur la calibration** — le jeu de **validation sert de jeu de calibration
  conforme**, **c'est-à-dire** qu'il ne sert pas à entraîner mais à régler le seuil. On te
  demandera d'où vient ce seuil.

## 1.3 La classe Q comme sonde OOD

- **Le protocole** — la classe Q est entièrement exclue de l'entraînement et sert uniquement à
  tester le comportement face à une morphologie jamais vue, **c'est-à-dire** qu'on cache
  volontairement une catégorie entière au modèle pour voir s'il s'en aperçoit.
- **Le nom technique** — un déplacement **sémantique contrôlé**, ou *novel-class shift*,
  **c'est-à-dire** qu'une catégorie nouvelle apparaît alors que tout le reste (patients,
  appareil, dérivations) est identique.
- **L'analogie qui le rend immédiat** — on apprend à un enfant à reconnaître chats, chiens et
  chevaux, puis on lui montre un kangourou. La bonne réponse n'est pas « chien », c'est « je ne
  sais pas ». Notre classe Q est le kangourou.

## 1.4 Le vrai problème : la confiance n'est pas une garantie

- **Le défaut des réseaux profonds** — ils sont **mal calibrés**, **c'est-à-dire** que leurs
  pourcentages ne correspondent pas à la réalité : une sortie de 0,99 ne signifie **pas** 99 %
  de chances d'être correct. *Exemple* : un réseau qui annonce « 99 % de confiance » sur mille
  battements devrait se tromper dix fois ; en pratique il se trompe souvent cent fois.
- **Le second défaut, plus grave** — hors du domaine d'apprentissage, **la confiance ne baisse
  pas**. *Autrement dit* : plus l'entrée est bizarre, plus le modèle devrait douter, et c'est
  parfois l'inverse qui se produit.
- **La limite des méthodes d'incertitude classiques** — bayésien, MC Dropout, ensembles et
  évidentiel produisent tous des **scores relatifs**, **c'est-à-dire** qu'ils savent **classer**
  les entrées de la plus sûre à la moins sûre, mais ne savent pas dire **combien** d'erreurs ils
  commettent. *Image* : un thermomètre sans graduation, qui indique « plus chaud » ou « plus
  froid » sans jamais donner de degrés. Utile pour comparer, inutilisable pour décider d'un
  seuil.
- **Ce dont un clinicien a besoin** — d'un énoncé de la forme « le vrai diagnostic est dans cet
  ensemble avec 95 % de probabilité », **c'est-à-dire** d'un chiffre sur lequel il puisse fonder
  une décision. C'est exactement ce que fournit la prédiction conforme.

# §2 — La prédiction conforme, à partir de zéro

*C'est le cœur de l'exposé. Lis cette section plusieurs fois.*

## 2.1 Le changement de paradigme

| | Classification ordinaire | Prédiction conforme |
|---|---|---|
| Sortie | une classe : « V » | un **ensemble** : {N, V} |
| Confiance | un score heuristique : 0,87 | une **garantie** : 95 % |
| Hypothèses | — | échangeabilité seulement |

- **Ce que cela change concrètement** — au lieu de forcer une réponse unique, on rend un ensemble
  dont on **sait** qu'il contient la vérité dans 95 % des cas, **c'est-à-dire** qu'on remplace
  « je pense que c'est V » par « c'est V ou N, et je me trompe au plus 5 fois sur 100 ».
- **L'analogie du médecin** — un bon clinicien incertain ne dit pas « c'est une angine » ; il dit
  « c'est une angine ou une pharyngite, il faut un test pour trancher ». **Il élargit sa réponse
  au lieu de deviner.** La prédiction conforme fait exactement cela, mais avec un taux d'erreur
  garanti par les mathématiques.
- **Le mécanisme qui rend la taille informative** — quand le modèle est sûr, l'ensemble se réduit
  à une seule classe ; quand il hésite, l'ensemble s'élargit. *C'est donc la taille elle-même qui
  devient le signal utile*, et non un score abstrait.

## 2.2 Le score de non-conformité

- **Ce qu'il mesure** — « à quel point cette étiquette est inhabituelle pour cette entrée »,
  **c'est-à-dire** un degré d'étrangeté. Grand signifie peu plausible.
- **L'exemple le plus simple** — $s(x,y) = 1 - \hat p_y$, **c'est-à-dire** « un moins la
  probabilité que le modèle accorde à cette étiquette ». *Chiffré* : si le modèle donne 90 % à
  la classe V, le score de V vaut 0,10, donc V est très conforme ; si le modèle ne donne que 2 %
  à la classe S, le score de S vaut 0,98, donc S est très peu conforme.

## 2.3 La procédure en trois étapes

- **Étape 1, calibrer** — on prend un jeu de calibration **disjoint de l'entraînement**, ici le
  jeu de validation avec ses 8 patients, et pour chaque battement on calcule le score de sa
  **vraie** étiquette. *Concrètement* : on obtient une liste de $n$ nombres, qui décrivent « à
  quel point le modèle trouve étrange la bonne réponse, quand on la lui souffle ».
- **Étape 2, prendre le quantile** — on fixe le taux d'erreur toléré $\alpha$, soit 0,05 pour une
  couverture de 95 %, puis on calcule le seuil :

$$\hat q = \text{quantile empirique d'ordre } \frac{\lceil (n+1)(1-\alpha)\rceil}{n}
\text{ des } s_i$$

- **Ce qu'est un quantile, en clair** — la valeur qui sépare une liste selon une proportion
  donnée, **c'est-à-dire** le niveau au-dessous duquel se trouvent 95 % des valeurs. *Exemple
  concret* : on range les 1 000 scores de calibration du plus petit au plus grand, et on prend
  le 951ᵉ. Ce nombre est notre seuil : **95 % des bonnes réponses ont un score inférieur**.
- **Étape 3, construire l'ensemble** — pour un nouveau battement, on retient toutes les classes
  dont le score ne dépasse pas ce seuil :

$$C(x) = \{\, k : s(x,k) \le \hat q \,\}$$

- **Lu en français** — « je garde toutes les réponses qui ne sont pas plus étranges que ce que
  j'ai l'habitude de voir pour une bonne réponse ».
- **Et c'est tout** — trois lignes de code après l'entraînement, **c'est-à-dire** sans toucher au
  modèle, sans le réentraîner, et sans rien changer à son architecture.

## 2.4 Pourquoi ça marche

- **La garantie** — $\mathbb{P}\big(y \in C(x)\big) \ge 1 - \alpha$, **c'est-à-dire** « la
  probabilité que la bonne réponse se trouve dans l'ensemble est au moins de 95 % ».
- **L'intuition, à savoir donner en une phrase** — si le battement de test est du même genre que
  ceux de calibration, alors son score a autant de chances de tomber à n'importe quel rang parmi
  les $n+1$ scores, **c'est-à-dire** qu'il n'a aucune raison d'être systématiquement plus étrange
  que les autres. La probabilité qu'il dépasse le seuil des 95 % est donc d'au plus 5 %.
- **L'analogie qui fait comprendre la preuve** — imagine 1 000 élèves rangés par taille, et un
  nouvel élève tiré de la même population : il a une chance sur 1 001 d'être le plus grand, et
  5 % de chances d'être parmi les 5 % les plus grands. **C'est tout l'argument.** La seule chose
  qu'il faut, c'est que le nouvel élève vienne bien de la même population.
- **Ce qu'est l'échangeabilité** — l'hypothèse que l'ordre des observations n'a pas d'importance
  statistique, **c'est-à-dire** que le point de test est « du même genre » que ceux de
  calibration. C'est la **seule** hypothèse : rien n'est supposé sur le modèle, rien n'est
  supposé sur la loi des données. *C'est pour cela qu'on dit la méthode « sans hypothèse de
  distribution » et « agnostique au modèle ».*
- ✍️ **Dérivation 1 à refaire à la main** — avec $n = 1000$ et $\alpha = 0{,}05$, calcule
  $\lceil 950{,}95 \rceil / 1000 = 0{,}951$. *Le résultat* : on vise 95,1 % au lieu de 95 %, et
  ce léger excès est la **correction de taille finie**, **c'est-à-dire** une petite marge de
  sécurité parce qu'on n'a pas une infinité de points de calibration. C'est elle qui explique une
  partie de notre sur-couverture.

## 2.5 Validité et efficacité, la distinction clé

- **Validité** — la couverture promise est-elle atteinte ? C'est une propriété **de la
  procédure**, **c'est-à-dire** qu'elle est garantie quel que soit le score utilisé, même un
  score absurde.
- **La démonstration par l'absurde, qui fait comprendre d'un coup** — imagine un score tiré
  complètement au hasard. La procédure reste **valide** : elle produira bien des ensembles
  contenant la bonne réponse 95 fois sur 100. Mais pour y arriver avec un score aléatoire, elle
  devra inclure presque toutes les classes à chaque fois. **La garantie est tenue, et l'outil est
  inutile.**
- **Efficacité** — les ensembles sont-ils petits ? C'est une propriété **du score**
  sous-jacent, **c'est-à-dire** de la qualité du modèle qui l'alimente.
- **La conséquence, qui est l'argument de l'article** — puisque la validité est acquise d'office
  et ne distingue personne, **la seule chose qui différencie deux méthodes conformes est
  l'efficacité**. C'est pourquoi tout notre travail porte sur le score : nous alimentons la
  procédure avec un score évidentiel plutôt qu'un softmax.

## 2.6 APS et RAPS

- **Le score naïf** $1 - \hat p_y$ — valide, mais peu adaptatif, **c'est-à-dire** qu'il ne tient
  pas compte de la forme de la distribution : il traite de la même façon un cas où deux classes
  se disputent la tête et un cas où une seule domine.
- **APS** (*Adaptive Prediction Sets*, ensembles adaptatifs) — on empile les classes par
  probabilité décroissante jusqu'à atteindre le seuil. *Exemple chiffré* : avec des probabilités
  de 0,55 pour N, 0,30 pour V et 0,15 pour S, on prend d'abord N, puis on ajoute V, et l'on
  s'arrête quand la masse accumulée suffit. Les ensembles grossissent donc naturellement sur les
  cas ambigus, ce qui est le comportement voulu.
- **Le défaut d'APS** — la queue bruitée des probabilités, **c'est-à-dire** les petites valeurs
  mal estimées en bas du classement, provoque parfois des ensembles très grands.
- **RAPS** (*Regularised APS*, APS régularisé) — même principe, mais on **pénalise** l'ajout des
  classes mal classées, **c'est-à-dire** qu'on rend de plus en plus coûteux le fait d'inclure une
  quatrième ou une cinquième classe. Les ensembles redeviennent compacts, sans perdre la
  garantie.
- **Notre choix et sa justification chiffrée** — RAPS par défaut, et nos mesures le confirment :
  1,14 classe en moyenne contre 1,16 pour APS, à couverture égale.

# §3 — La tête évidentielle

- **La question que ça règle** — pourquoi ne pas simplement conformaliser un softmax ? Parce que
  l'efficacité dépend du score, **c'est-à-dire** de la qualité de ce qu'on donne à manger à la
  procédure, et que le softmax est un mauvais score.
- **La mécanique, en trois étapes** :

$$e_k = \mathrm{Softplus}(w_k^\top h + b_k) \ge 0 \qquad \text{(preuve pour la classe } k)$$
$$\alpha_k = e_k + 1, \qquad S = \sum_c \alpha_c \qquad \text{(paramètres de Dirichlet)}$$
$$\hat p_k = \frac{\alpha_k}{S} \qquad \text{(probabilité prédite)}$$

- **Étape 1, lue en clair** — le réseau produit une **quantité de preuve** par classe,
  **c'est-à-dire** un compteur d'arguments en faveur de chaque réponse, forcé d'être positif :
  au pire on a zéro argument, jamais « moins trois ».
- **Étape 2, lue en clair** — on ajoute 1 à chaque compteur, et $S$ est le total, **c'est-à-dire**
  la quantité de preuve accumulée toutes classes confondues.
- **Étape 3, lue en clair** — la probabilité d'une classe est sa part du total, exactement comme
  un score électoral. *Chiffré* : 21 voix sur 25 donnent 84 %.
- **L'idée profonde derrière** — au lieu de produire **un point** dans l'espace des réponses
  possibles, on produit **une tache**. *Avec trois classes*, l'espace des réponses est un
  triangle : le softmax plante un drapeau en un point précis, l'évidentiel dessine une zone. Une
  tache serrée signifie « je suis sûr de cette répartition », une tache qui couvre tout le
  triangle signifie « je n'en sais rien ».
- **Pourquoi le « +1 » est essentiel** — en l'absence totale de preuve, tous les $\alpha$ valent
  1, **c'est-à-dire** que la tache couvre uniformément tout le triangle : c'est l'ignorance
  explicite. *Un softmax ne peut pas exprimer cela*, puisque ses sorties doivent sommer à 1 et
  qu'il doit toujours désigner un gagnant.
- ✍️ **Dérivation 2 à refaire à la main** — vérifie que si toutes les preuves sont nulles,
  $\alpha_k = 1$ pour tout $k$, donc $\hat p_k = 1/C$, soit une prédiction parfaitement uniforme ;
  et que $S$ croît avec la preuve accumulée, ce qui en fait une **masse de confiance**.
- **L'avantage décisif ici : une seule passe avant** — une « passe » est un calcul complet du
  réseau, de l'entrée à la sortie. Le MC Dropout en demande $T$, typiquement 20 à 50, et un
  ensemble en demande $M$, typiquement 5. *Nous n'en demandons qu'une.* **Pour un appareil
  embarqué dans un dispensaire, c'est la différence entre déployable et non déployable.**

# §4 — L'architecture et la règle de triage

## 4.1 Le backbone, volontairement banal

- **Ce qu'est un backbone** — la partie du réseau qui lit le signal et en extrait des
  caractéristiques utiles, **c'est-à-dire** qui transforme un tracé brut en un résumé numérique
  exploitable, avant qu'une dernière couche ne décide.
- **Celui que nous utilisons** — un CNN 1-D standard : quatre blocs convolutifs
  (Conv → BatchNorm → ReLU, de 32 à 256 canaux), dropout, *global average pooling*, puis la tête
  EDL.
- **Ce que fait une convolution, en une image** — elle fait glisser un petit filtre le long du
  tracé et note, à chaque position, à quel point le motif recherché est présent. **C'est une
  loupe qu'on promène le long du signal.** Le « 1-D » signifie simplement que l'ECG est un signal
  à une seule dimension, le temps, contrairement à une image qui en a deux.
- **Ce que fait le *global average pooling*** — il remplace chaque détecteur par sa valeur
  moyenne sur tout le tracé, **c'est-à-dire** qu'il résume « ce motif est présent, en moyenne, à
  tel degré » sans garder l'endroit où il apparaît.
- **La question qu'on te posera** — « pourquoi un backbone si ordinaire ? ».
- **La réponse, qui est forte et figure dans l'article** — parce que le backbone **n'est pas une
  contribution**. La prédiction conforme s'applique à n'importe quel classifieur, donc utiliser
  une architecture neutre **démontre que les garanties viennent du cadre** et non d'une
  architecture taillée sur mesure. *C'est un argument de généralité, pas un aveu de faiblesse* :
  si ça marche avec un réseau banal, ça marchera avec le vôtre.
- **L'entraînement** — `WeightedRandomSampler` pour le déséquilibre, **c'est-à-dire** qu'on tire
  les battements rares plus souvent que les fréquents, sinon le réseau ne verrait presque jamais
  de S ; puis un *warmup* du taux d'apprentissage suivi d'un recuit cosinus, **c'est-à-dire**
  qu'on démarre à petits pas, qu'on accélère, puis qu'on ralentit pour se poser précisément.
  Cinq graines.

## 4.2 Le pipeline complet

$$x \rightarrow \text{CNN 1-D} \rightarrow \text{tête EDL } (\alpha = e+1)
\rightarrow \underbrace{\text{conforme APS/RAPS}}_{\text{seuil } \hat q \text{ du jeu de calibration}}
\rightarrow C(x) \rightarrow \text{décision}$$

- **La lecture étape par étape** — le battement entre à gauche ; le CNN le résume ; la tête EDL
  convertit ce résumé en preuve par classe ; la couche conforme compare ces scores au seuil
  calculé une fois pour toutes sur la validation ; il en sort un ensemble de classes ; et la
  taille de cet ensemble déclenche la décision clinique.

## 4.3 La règle de triage par taille d'ensemble

- **C'est la contribution la plus concrète de l'article** :

| Taille | Décision clinique | Ce que cela veut dire |
|---|---|---|
| $\lvert C(x)\rvert = 1$ | **Classement automatique** | une seule réponse tient, le système tranche seul |
| $2 \le \lvert C(x)\rvert < K$ | **Escalade au cardiologue** | plusieurs réponses tiennent, un humain départage |
| $\lvert C(x)\rvert = K$ | **Abstention** | toutes les réponses tiennent, donc aucune information |

- **Pourquoi cette règle est astucieuse** — elle ne demande **aucun seuil supplémentaire à
  régler**, **c'est-à-dire** qu'on ne choisit pas arbitrairement « au-dessus de 0,7 je fais
  confiance ». La taille de l'ensemble est déjà une conséquence de la garantie : il suffit de la
  lire.
- **Ce que cette règle accomplit** — elle transforme une propriété **statistique**, la
  couverture, en une **politique de décision** actionnable. *C'est précisément le pas que la
  littérature ECG n'avait pas franchi* : elle se servait des ensembles conformes comme d'un
  simple drapeau binaire fiable ou non fiable, sans graduer l'action.

# §5 — Les métriques

- **Couverture empirique** — la fraction des cas où l'ensemble contient bien la vraie classe,
  **c'est-à-dire** le taux de réussite réellement observé, à comparer à celui qu'on avait promis.
  *Exemple* : sur 10 000 battements de test, si la vraie classe est dans l'ensemble 9 850 fois,
  la couverture empirique est de 98,5 %.
- ⚠️ **Le piège à ne jamais commettre** — couverture **n'est pas** exactitude. Un ensemble {N, V}
  qui contient la bonne réponse « couvre » correctement, **même s'il n'a pas tranché**. C'est la
  confusion la plus grave possible en séance : si on t'entend dire « nous garantissons 95 % de
  précision », l'erreur est rédhibitoire.
- **Taille moyenne d'ensemble** — la mesure d'**efficacité**, **c'est-à-dire** de l'utilité
  pratique. *Lecture* : 1,14 signifie qu'en moyenne l'ensemble contient un peu plus d'une classe,
  donc que l'immense majorité des battements reçoit une réponse unique. À couverture égale, plus
  petit est meilleur.
- **Taux d'escalade** (*deferral*) — la fraction des battements transmis au clinicien parce que
  l'ensemble en contient au moins deux, **c'est-à-dire** la charge de travail humaine engendrée.
  *C'est le chiffre qui intéresse directement un chef de service.*
- **Taux d'abstention totale** — la fraction où l'ensemble contient **toutes** les classes,
  **c'est-à-dire** les cas où le système n'apporte strictement aucune information. Chez nous :
  zéro.
- **Accuracy sélective** — l'exactitude top-1 sur les seuls cas que le système traite tout seul,
  **c'est-à-dire** la qualité de ce qu'il fait sans aide. *C'est le chiffre qui dit si l'on peut
  lui faire confiance sur les cas qu'il garde.*

# §6 — Les résultats

## 6.1 Couverture et efficacité

- **Comment lire la notation « ± »** — le premier nombre est la moyenne sur les cinq
  entraînements, le second l'écart-type, **c'est-à-dire** l'ampleur typique de la variation d'une
  graine à l'autre. *Nos écarts-types de 0,4 point sont faibles*, ce qui signale un résultat
  stable — à l'inverse de bien des travaux sur MIT-BIH.

| Méthode | Jeu / cible | Couverture empirique | Taille moyenne | Escalade |
|---|---|---|---|---|
| APS | ID, 90 % | 98,3 ± 0,4 | 1,08 ± 0,02 | — |
| RAPS | ID, 90 % | 98,3 ± 0,4 | 1,07 ± 0,02 | — |
| APS | ID, 95 % | 98,6 ± 0,4 | 1,16 ± 0,06 | — |
| **RAPS** | **ID, 95 %** | **98,5 ± 0,4** | **1,14 ± 0,05** | **11,1 %** |
| RAPS | OOD (classe Q), 95 % | — | 1,58 | **40,8 %** |

- **La garantie est tenue à tous les niveaux** — 98,5 % de couverture réelle pour une cible de
  95 %, **c'est-à-dire** que la vraie classe se trouve bien dans l'ensemble au moins aussi
  souvent qu'on l'avait promis. *C'est le résultat central* : la théorie se vérifie sur des
  données réelles.
- **Les ensembles sont compacts** — 1,14 classe en moyenne, **c'est-à-dire** que l'immense
  majorité des battements reçoit une réponse unique et que seuls quelques-uns en reçoivent deux.
  *Si la taille moyenne avait été 3 ou 4*, la garantie aurait été tenue mais le système aurait
  été inutilisable.
- **RAPS bat APS** à couverture égale, avec 1,14 contre 1,16, ce qui justifie notre choix par
  défaut.
- **Le comportement OOD est exactement celui qu'on recherche** — sur les battements inconnus, la
  taille monte à 1,58 et l'escalade à **40,8 %**, contre 11,1 % en distribution. *Autrement dit* :
  une morphologie inconnue est renvoyée au clinicien près de **quatre fois plus souvent** qu'un
  battement familier, **sans qu'on ait eu à régler quoi que ce soit pour cela**. Le même seuil
  unique produit les deux comportements.
- **Aucune abstention totale** — 0,0 %, **c'est-à-dire** qu'aucun battement n'aboutit à un
  ensemble contenant les cinq classes. *Le système n'est jamais complètement perdu*, il hésite au
  pire entre deux ou trois possibilités.
- **Accuracy sélective de 98,9 %** sur les cas traités automatiquement, **c'est-à-dire** que sur
  ce qu'il garde pour lui, le système se trompe environ une fois sur cent.

## 6.2 Pourquoi 98,5 % et non 95 % ?

- **Pourquoi la question viendra** — elle est quasi certaine, parce que l'écart de 3,5 points
  saute aux yeux et ressemble à une erreur de calibration.
- **La réponse de principe** — la garantie est une **borne inférieure**, **c'est-à-dire** une
  promesse de type « au moins 95 % ». *Dépasser une borne inférieure n'est pas une faute*, c'est
  le fonctionnement normal.
- **Première cause, la correction de taille finie** — le quantile vise délibérément un peu
  au-dessus de la cible pour compenser le fait qu'on ne dispose que d'un nombre fini de points de
  calibration.
- **Seconde cause, la discrétisation** — avec cinq classes et une distribution très déséquilibrée,
  les scores sont très concentrés, **c'est-à-dire** qu'il n'existe pas de seuil permettant
  d'atteindre exactement 95 %. *Concrètement* : en déplaçant le seuil d'un cran on passe de 93 %
  à 98 %, sans valeur intermédiaire accessible. On prend donc le premier qui respecte la
  promesse.
- **Le coût réel, qu'il faut dire** — des ensembles un peu plus grands que nécessaire, donc un peu
  plus d'escalades que le strict minimum. **Le système est conservateur**, ce qui est le bon sens
  du côté de la sécurité, mais c'est bien un coût et non un bonus.

## 6.3 L'ablation : évidentiel contre softmax

- **Ce qu'est une ablation** — une expérience où l'on change **une seule chose** pour mesurer ce
  qu'elle apportait, tout le reste étant rigoureusement identique. *Ici* : même backbone, même
  entraînement, même calendrier, **seule la tête change**.

| Tête | Couverture | Taille (ID) | Escalade OOD | Acc. sélective |
|---|---|---|---|---|
| Softmax (référence) | 98,9 | 1,25 | 56,2 % | 98,9 |
| **Évidentielle (nôtre)** | 98,5 | **1,14** | **40,8 %** | 98,9 |

- **Pourquoi cette comparaison est la bonne** — comme la garantie de couverture est acquise des
  deux côtés et que l'accuracy sélective est **identique** à 98,9 %, les deux systèmes sont
  équivalents sur tout **sauf** sur l'efficacité. *Toute différence observée est donc
  attribuable à la tête, et à rien d'autre.*
- **Le résultat** — la tête évidentielle produit des ensembles plus petits, 1,14 contre 1,25, et
  escalade beaucoup moins : 11,1 % contre 22,5 % en distribution.
- **La conséquence clinique, qui est l'argument le plus net de l'article** — **la tête
  évidentielle divise par deux le sur-renvoi** d'un softmax entraîné dans des conditions
  identiques. *Traduit en charge de travail* : à qualité de diagnostic rigoureusement égale, le
  cardiologue voit **deux fois moins de cas inutiles**. Sur un service qui traite mille
  battements par jour, cela fait une centaine de relectures évitées quotidiennement.

## 6.4 La politique de triage, en un chiffre

- **Le résumé opérationnel** — près de **89 % des battements connus sont traités automatiquement
  à 98,9 % d'exactitude**, et le cardiologue voit les 11 % restants **plus** 40,8 % des
  morphologies inconnues.
- **Comment présenter cela à un clinicien** — « le système prend en charge neuf battements sur
  dix en se trompant une fois sur cent, et il vous remonte en priorité ce qu'il n'a jamais vu ».
  *C'est la phrase qui transforme des métriques en proposition de service.*

# §7 — Positionnement par rapport à l'existant

| Approche | Garantie | Passes | Post-hoc | Sortie clinique |
|---|---|---|---|---|
| Calibration post-hoc | aucune | 1 | oui | confiance rééchelonnée |
| Bayésien / MC Dropout | aucune | $T$ | non | seuil de confiance |
| Ensembles profonds | aucune | $M$ | non | seuil de confiance |
| Évidentiel / prior nets | aucune | 1 | non | seuil d'incertitude |
| CP sur softmax | couverture marginale | 1 | oui | ensemble |
| CP en imagerie médicale | couverture marginale | 1 | oui | drapeau fiable / non fiable |
| **Nôtre** | **couverture marginale** | **1** | **oui** | **auto / escalade / abstention** |

- **Comment lire les quatre colonnes** — la *garantie* dit si la méthode promet un taux d'erreur
  ou se contente d'un score ; les *passes* disent combien de fois il faut faire tourner le réseau
  par battement, donc le coût ; *post-hoc* dit si l'on peut l'appliquer à un modèle existant sans
  le réentraîner ; et la *sortie clinique* dit ce que le médecin reçoit concrètement.
- **Le vide identifié, première branche** — les méthodes d'incertitude ECG donnent un score sans
  garantie, tandis que les méthodes conformes donnent une garantie mais **l'appliquent au score
  le plus faible disponible**, le softmax. *Personne n'avait réuni les deux bouts.*
- **Deuxième branche** — la couverture est une propriété statistique, alors que le triage exige
  une **règle de décision**. *Autrement dit* : savoir que la bonne réponse est dans l'ensemble
  95 fois sur 100 ne dit pas encore **quoi faire** du battement qu'on a sous les yeux. Le passage
  de la taille de l'ensemble à une action graduée n'était pas formalisé dans la littérature ECG.
- **Troisième branche** — le comportement des ensembles conformes face à des classes nouvelles
  est rarement quantifié **en même temps** que l'efficacité en distribution. *Or les deux
  comptent ensemble* : un système très compact mais aveugle à la nouveauté serait dangereux, et
  un système très prudent mais toujours hésitant serait inutile.

# §8 — La limite la plus sévère : marginale n'est pas par classe

*Prépare cette section en priorité : c'est la question qui peut te déstabiliser, et l'article y
répond déjà, ce qui est ta force.*

## 8.1 Le fait

- **Ce que signifie « marginale »** — la garantie porte sur l'erreur **moyennée sur toute la
  population de test**, **c'est-à-dire** sur le total, sans distinction de catégorie. *C'est une
  moyenne, et une moyenne peut cacher des situations très inégales.*
- **L'origine mécanique du problème** — la classe N représente **95 % des battements**, donc le
  seuil calculé sur l'ensemble des données est, pour l'essentiel, **le seuil des battements
  normaux**. *Les classes rares n'ont presque pas voix au chapitre dans son calcul.*
- **L'audit par classe, à la cible de 95 %** :

| Classe | Couverture réelle |
|---|---|
| N | **1,000** |
| V | 0,919 ± 0,091 |
| **S** | **0,266 ± 0,198** |
| Pire patient (sur 11) | 0,831 ± 0,200 |

- **Ce que ces chiffres disent** — sur les battements normaux, la garantie est dépassée : la
  bonne réponse est **toujours** dans l'ensemble. Sur les supraventriculaires, elle n'y est que
  **26,6 %** du temps, **c'est-à-dire** que trois fois sur quatre l'ensemble proposé ne contient
  même pas le bon diagnostic.
- **Ce qu'il faut énoncer soi-même, sans détour** — un clinicien qui lit un ensemble pour un
  battement supraventriculaire suspecté est **beaucoup moins protégé** que les 98,5 % affichés ne
  le laissent croire. *Et c'est d'autant plus gênant que S est précisément une classe à enjeu*,
  puisqu'elle compte pour la détection de la fibrillation auriculaire.

## 8.2 La réparation, et pourquoi on ne l'applique pas

- **Ce que fait Mondrian** — il calcule **un seuil par classe** au lieu d'un seuil global,
  **c'est-à-dire** qu'il découpe le problème en cases et calibre chaque case séparément. *Le nom
  vient du peintre Piet Mondrian, dont les tableaux sont faits de cases colorées.*

| | Marginale | Mondrian |
|---|---|---|
| Couverture pire classe | 0,266 (S) | **0,948 ± 0,003** |
| Couverture classe S | 0,266 | **0,976** |
| Taille moyenne | **1,14** | 2,10 |
| Taux d'escalade | **11,1 %** | **89,6 %** |

- **La réparation fonctionne vraiment** — la couverture de la pire classe passe de 0,266 à 0,948,
  donc le problème d'équité est bel et bien résolu.
- **Mais elle annule le bénéfice clinique** — la taille moyenne double et l'escalade passe à
  **89,6 %**, **c'est-à-dire** que près de neuf battements sur dix remontent au cardiologue. *Le
  système cesse alors d'être un outil de tri* : il ne fait plus gagner de temps à personne.
- **Une contrainte supplémentaire, technique celle-là** — Mondrian exige **assez de points de
  calibration dans chaque classe** pour y calculer un quantile fiable, et les classes AAMI les
  plus rares de MIT-BIH n'en fournissent pas. *On ne peut pas estimer un seuil à 95 % sur une
  poignée d'exemples.*

## 8.3 La conclusion à formuler mot pour mot

- **La phrase à retenir** — « la validité conditionnelle est une exigence sur l'**exactitude du
  modèle de base sur les classes minoritaires**, pas quelque chose qu'un emballage post-hoc peut
  fournir. Le point de fonctionnement que nous rapportons est efficace en agrégat et
  **explicitement inégal entre classes**. »
- **Pourquoi cette phrase est forte** — elle **déplace correctement la responsabilité** : le
  problème ne vient pas de la prédiction conforme, qui fait exactement ce qu'elle promet, mais du
  classifieur sous-jacent, qui est mauvais sur la classe S. *Aucun habillage statistique ne peut
  réparer un modèle qui ne sait pas reconnaître une catégorie.*
- **L'argument qui achève la réponse** — une **étude compagnon** traite ce compromis et ses axes
  de conditionnement en détail, ce qui montre que le problème est **traité, pas éludé**.

# §9 — Les autres limites

- **Le protocole OOD est étroit** — exclure la classe Q mesure un déplacement de **classe
  nouvelle**, **c'est-à-dire** l'apparition d'une catégorie inédite, mais à l'intérieur des mêmes
  enregistrements, des mêmes patients, des mêmes dérivations et du même matériel.
  - *Première conséquence* — les 40,8 % d'escalade disent à quelle fréquence une morphologie
    inconnue est remontée, et **rien** sur les déplacements de covariables qui dominent en
    déploiement réel : placement différent des électrodes, autre capteur, artefacts de mouvement,
    changement de population.
  - *Deuxième conséquence, la plus subtile* — ce type de déplacement **n'est pas estimable**
    depuis les données de calibration, donc les méthodes de repondération conçues pour un
    déplacement connu ne s'appliquent pas. **L'échangeabilité, et donc la garantie, ne sont pas
    revendiquées sur le jeu OOD** — *et c'est précisément pourquoi la case « couverture » est
    vide dans cette ligne du tableau*. Sache expliquer cette case vide : elle fait très bonne
    impression, parce qu'elle montre qu'on n'a pas étendu la garantie au-delà de ce qu'elle
    couvre.
  - *Troisième conséquence* — la classe Q est **petite et hétérogène**, **c'est-à-dire** qu'elle
    mélange battements stimulés et battements simplement illisibles, deux choses très
    différentes. Le taux d'escalade repose donc sur un échantillon étroit et composite.
- **Une seule source de données** — rien n'a été reproduit sur une cohorte externe comme PTB-XL.
  *La formulation exacte à employer* : les résultats montrent que le cadre **se comporte comme
  prévu sur MIT-BIH**, et non qu'il se transfère ailleurs.
- **La sur-couverture** — 98,5 % au lieu de 95 %, donc des ensembles plus grands que nécessaire
  et un conservatisme assumé mais réel, qui coûte en escalades inutiles.

---

# PARTIE V — Préparation de l'exposé

# §10 — Banque de questions

*Réponds à voix haute **avant** de lire la réponse.*

## A. Sur la prédiction conforme

- **Q1. Qu'est-ce que la prédiction conforme, en une phrase ?** — Une procédure qui transforme
  n'importe quel score en ensembles de prédiction contenant la vraie classe avec une probabilité
  choisie d'avance, sans hypothèse sur le modèle ni sur la distribution des données.
- **Q2. Quelle est la seule hypothèse ?** — L'échangeabilité entre les données de calibration
  et de test, c'est-à-dire que l'ordre des observations n'a pas d'importance statistique. C'est
  plus faible que l'hypothèse i.i.d.
- **Q3. D'où vient le seuil ?** — Du jeu de calibration, ici le jeu de validation avec ses 8
  patients disjoints : on calcule le score de la vraie étiquette pour chaque point, puis le
  quantile d'ordre $\lceil (n+1)(1-\alpha)\rceil / n$.
- **Q4. Pourquoi le $(n+1)$ et le plafond ?** — C'est la correction de taille finie : avec $n$
  points de calibration, le point de test est le $(n+1)$-ième. Elle garantit la couverture en
  échantillon fini, et pas seulement asymptotiquement.
- **Q5. Quelle différence entre validité et efficacité ?** — La validité est une propriété de la
  procédure : la couverture est atteinte quel que soit le score, même mauvais. L'efficacité est
  une propriété du score : elle détermine la taille des ensembles. C'est pourquoi améliorer le
  score est la seule marge de manœuvre.
- **Q6. Pourquoi RAPS plutôt qu'APS ?** — APS accumule la masse par ordre décroissant et souffre
  de la queue bruitée des probabilités, ce qui produit parfois de très grands ensembles. RAPS
  pénalise l'inclusion des classes mal classées, donc des ensembles plus compacts à validité
  préservée : 1,14 contre 1,16 chez nous.
- **Q7. Votre couverture est de 98,5 % pour une cible de 95 %. N'est-ce pas un échec de
  calibration ?** — Non : la garantie est une borne inférieure, et la dépasser est le
  comportement normal. Cela vient de la correction de taille finie et de la discrétisation sur
  cinq classes très déséquilibrées. Le coût réel est un conservatisme, donc des ensembles
  légèrement plus grands et un peu plus d'escalades.

## B. Sur la méthode

- **Q8. Pourquoi un backbone aussi ordinaire ?** — Parce qu'il n'est pas la contribution. Le
  cadre conforme s'applique à n'importe quel classifieur, et un backbone neutre démontre que la
  garantie vient du cadre et non d'une architecture ajustée.
- **Q9. Qu'apporte la tête évidentielle, puisque la garantie ne dépend pas du score ?** — La
  garantie non, mais l'efficacité oui. À couverture et accuracy sélective identiques, la tête
  évidentielle donne des ensembles de 1,14 au lieu de 1,25 et escalade 11,1 % au lieu de 22,5 % :
  elle divise par deux le sur-renvoi.
- **Q10. Pourquoi pas un ensemble profond, qui est la meilleure référence empirique ?** — Parce
  qu'il coûte $M$ fois l'entraînement et l'inférence, ce qui est rédhibitoire sur un appareil
  contraint, et qu'il ne fournit toujours aucune garantie. Notre tête donne un signal épistémique
  en une seule passe.
- **Q11. Quel est le coût d'inférence de votre couche conforme ?** — Nul ou presque : une simple
  comparaison de scores à un seuil pré-calculé. La calibration se fait une fois, hors ligne, et
  aucun réentraînement n'est nécessaire.

## C. Les questions dures

- **Q12. Votre couverture sur la classe S est de 26,6 %. Votre garantie n'est-elle pas
  trompeuse ?** — *(La question critique ; réponds sans détour, c'est dans l'article.)* La
  garantie est marginale, et nous l'écrivons explicitement. Comme la classe N pèse 95 % du test,
  le quantile marginal est essentiellement celui des battements normaux. L'audit par classe donne
  1,000 sur N, 0,919 sur V et 0,266 sur S, et nous le publions. La calibration de Mondrian répare
  ce défaut, avec une couverture pire classe à 0,948, mais fait passer l'escalade de 11,1 % à
  89,6 %, ce qui détruit l'utilité clinique. La leçon est que la validité conditionnelle est une
  exigence sur l'exactitude du modèle de base sur les classes rares, pas quelque chose qu'un
  emballage post-hoc peut fournir. Une étude compagnon traite ce point en détail.
- **Q13. Si la garantie ne tient pas sur l'OOD, à quoi sert le chiffre de 40,8 % ?** — Il ne
  s'agit pas d'une garantie mais d'un comportement mesuré : nous ne revendiquons pas
  l'échangeabilité sur le jeu OOD, raison pour laquelle la case couverture y est vide. Le chiffre
  dit qu'une morphologie inconnue est escaladée près de quatre fois plus souvent qu'un battement
  familier, ce qui est la propriété de sécurité attendue.
- **Q14. Votre OOD n'est qu'une classe retirée. Et le bruit, les artefacts, le changement de
  matériel ?** — Non couverts, et nous l'écrivons. Nous mesurons un déplacement sémantique à
  patients, dérivations et matériel constants ; les déplacements de covariables qui dominent en
  déploiement ne sont pas évalués ici, et ne sont pas estimables depuis notre calibration.
- **Q15. Est-ce déployable aujourd'hui dans un hôpital sénégalais ?** — Le cadre est
  techniquement déployable, puisqu'il est post-hoc, agnostique au backbone et sans surcoût
  d'inférence. Mais pas en l'état sur le plan clinique : la validation externe est absente, et
  surtout la couverture est très inégale entre classes. Il faudrait d'abord améliorer
  l'exactitude du modèle de base sur les classes minoritaires.
- **Q16. En quoi est-ce nouveau ? La prédiction conforme existe depuis les années 2000.** — La
  procédure, oui. Ce qui est nouveau ici est la combinaison : conformaliser un score évidentiel
  plutôt qu'un softmax, formaliser la cardinalité en règle de triage à trois niveaux, et
  quantifier le comportement sous classe nouvelle en même temps que l'efficacité en distribution.
  Dans la littérature ECG, le score conformalisé est presque toujours un softmax et l'ensemble
  sert de simple drapeau binaire.

## D. Phrases de secours

- « La garantie est marginale, pas conditionnelle par classe — nous l'auditons et nous publions
  l'inégalité. »
- « La validité vient de la procédure ; l'efficacité vient du score. C'est pourquoi nous
  travaillons sur le score. »
- « Ce déplacement n'est pas couvert par notre protocole, je ne veux pas extrapoler. »
- « Post-hoc, agnostique au backbone, gratuit à l'inférence. »

# §11 — Plan de l'exposé (15 min + 5 min)

| Temps | Contenu | À ne pas oublier |
|---|---|---|
| 0:00–1:30 | **Le problème** : cardiologues rares, et un 0,99 de softmax ne vaut pas 99 % de chances | pose le besoin d'un énoncé de fiabilité |
| 1:30–4:00 | **La prédiction conforme** : calibrer, quantile, ensemble | fais-le au tableau, lentement |
| 4:00–5:00 | **Validité contre efficacité** : la validité est acquise, seule l'efficacité se gagne | c'est la charnière de l'argument |
| 5:00–6:30 | **La tête évidentielle** : $\alpha = e+1$, ignorance explicite, une seule passe | insiste sur le coût d'inférence |
| 6:30–7:30 | **La règle de triage** : singleton, multi, complet → auto, escalade, abstention | la contribution concrète |
| 7:30–8:30 | **Le protocole** : MIT-BIH, 29/8/11 patients disjoints, Q en OOD, 5 graines | lie le patient-disjoint à l'échangeabilité |
| 8:30–11:00 | **Les résultats** : 98,5 %, 1,14, 11,1 % et 40,8 %, 98,9 % | puis l'ablation, 1,14 contre 1,25 |
| 11:00–13:00 | **La limite** : marginale n'est pas par classe, S à 0,266, Mondrian et son prix | **dis-le toi-même, c'est ta force** |
| 13:00–14:30 | **Portée OOD** : classe nouvelle seulement, pas de garantie revendiquée là | mono-source, pas de PTB-XL |
| 14:30–15:00 | **Conclusion** : post-hoc, gratuit, déployable ; suite PTB-XL et Mondrian | remercie le projet FIRST SIPREC-SEN |

- **Variante 10 minutes** — réduis le positionnement à une phrase et supprime le bloc détaillé
  sur la portée OOD. Ne supprime **jamais** le bloc sur la couverture par classe.
- **Spécifique au distanciel** — annonce au début que tu prendras les questions à la fin ;
  répète chaque question avant d'y répondre, car le son est souvent mauvais ; et garde les deux
  tableaux de chiffres sur une diapositive de secours que tu peux rappeler vite.

# §12 — Auto-test, à voix haute et sans notes

- Explique la prédiction conforme en deux minutes à quelqu'un qui n'en a jamais entendu parler.
- Écris au tableau la formule du quantile et explique le rôle du $(n+1)$.
- Donne la différence entre validité et efficacité, et pourquoi elle justifie la tête
  évidentielle.
- Récite les cinq chiffres : couverture, taille, escalade ID, escalade OOD, accuracy sélective.
- Explique pourquoi 98,5 % au lieu de 95 % n'est pas un défaut.
- Expose le problème de la couverture par classe **et** le prix de Mondrian, sans notes.
- Explique pourquoi la garantie n'est pas revendiquée sur le jeu OOD.
- Justifie le backbone ordinaire en trente secondes.

# §13 — Vocabulaire français / anglais

| Français | Anglais | Note |
|---|---|---|
| prédiction conforme | conformal prediction | — |
| ensemble de prédiction | prediction set | jamais « ensemble » seul |
| couverture (marginale / conditionnelle) | (marginal / conditional) coverage | — |
| score de non-conformité | non-conformity score | — |
| échangeabilité | exchangeability | — |
| sans hypothèse de distribution | distribution-free | — |
| jeu de calibration | calibration set | ici, le jeu de validation |
| taux d'escalade | deferral rate | — |
| abstention | abstention | — |
| validité / efficacité | validity / efficiency | la distinction clé |
| par classe (Mondrian) | class-conditional (Mondrian) | — |
| déplacement de classe nouvelle | novel-class shift | — |
| déplacement de covariables | covariate shift | — |

- ⚠️ **Le faux ami à éviter** — en français, dire « ensemble » tout court prête à confusion avec
  les *deep ensembles*. Dis toujours « **ensemble de prédiction** ».

# §14 — Ce qu'il ne faut jamais dire

- ❌ « Notre méthode garantit 95 % de précision. » → ✅ « Elle garantit que l'ensemble contient
  la vraie classe dans 95 % des cas. » *(Couverture et exactitude sont deux choses différentes ;
  c'est l'erreur la plus grave.)*
- ❌ « La garantie vaut pour chaque classe. » → ✅ « La garantie est marginale ; par classe, elle
  est inégale, et nous l'auditons. »
- ❌ « Le modèle détecte l'OOD. » → ✅ « Les ensembles grossissent sur les morphologies inconnues,
  ce qui déclenche l'escalade près de quatre fois plus souvent. »
- ❌ « Notre architecture est meilleure. » → ✅ « L'architecture est délibérément neutre ; la
  contribution est le cadre. »
- ❌ « 98,5 % c'est mieux que 95 %. » → ✅ « C'est une sur-couverture attendue, au prix d'un léger
  conservatisme. »
- ❌ Esquiver la classe S. → ✅ L'énoncer soi-même avec le chiffre de Mondrian, car c'est un
  résultat et non un aveu.
