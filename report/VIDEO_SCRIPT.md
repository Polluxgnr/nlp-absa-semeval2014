# Script vidéo · 10 minutes · 1 personne

Projet individuel (le sujet dit « personnal project », équipe seulement si le prof l'accepte).
Chaque partie : **À l'écran** = ce qu'on montre, **À dire** = l'idée, à reformuler avec tes mots.
Règle : chaque choix est suivi de sa raison. Pas d'intro, pas de remplissage.

Les valeurs `[tables.md]` viennent de `results/tables.md` (`python -m scripts.make_tables`) : à remplir avant d'enregistrer.

**Avant d'enregistrer** : `streamlit run app.py` lancé (domaine laptops, système transformer déjà chargé),
onglets ouverts sur `results/tables.md`, `results/error_analysis/.../summary.md`, `models/advanced.py`,
`notebooks/analysis.ipynb`. Zoom navigateur 125 %. Enregistrement : OBS ou `Win + Alt + R`.

---

## 1. Le problème · 0:00 – 0:45

**À l'écran** : la démo, avec l'avis *« The battery life is amazing but the screen is too dim and support never answered. »*

**À dire**
- « Cet avis est positif sur la batterie, négatif sur l'écran et sur le support. Un score global ne sert à rien. »
- « Objectif : trouver chaque aspect cité et l'opinion sur chacun. C'est l'ABSA, sur le benchmark SemEval-2014, avis laptops et restaurants. »

## 2. Données et métrique · 0:45 – 2:00

**À l'écran** : tableau « Dataset » du README.

**À dire**
- « Trois sous-tâches : extraire les aspects, classer leur polarité, puis les deux ensemble. »
- « Environ 3 000 phrases d'entraînement par domaine. Les classes sont déséquilibrées : 53 % des aspects laptops du test sont positifs. Donc je prends le **macro-F1**, qui pèse chaque classe pareil ; l'accuracy récompenserait un modèle qui dit toujours "positif". »
- « Je découpe 10 % du train en **dev** pour choisir les hyperparamètres et l'epoch. Le **test n'est utilisé qu'une fois**, à la fin, sinon les scores sont optimistes. »
- « Je vérifie que chaque offset de caractères correspond bien au terme, et je retire la classe `conflict` de la polarité, comme la littérature, pour comparer. »

## 3. Méthode · 2:00 – 4:30

**À l'écran** : tableau « Model Architecture » du README, puis `models/advanced.py` sur `encode_aspects` et `JointABSA`.

**À dire**
- « **Baselines d'abord**, pour savoir ce qu'un modèle simple fait déjà : lexique des aspects du train, tagger par régression logistique, VADER, et TF-IDF + régression logistique. Si un transformer ne bat pas TF-IDF, il ne sert à rien. »
- « **Extraction** : étiquetage B-I-O. Le piège, c'est que le tokenizer coupe les mots en sous-tokens. J'utilise les *offsets* du tokenizer pour aligner les étiquettes, puis je recolle les prédictions aux mots entiers. »
- « **Polarité** : entrée en paire, `[CLS] phrase [SEP] aspect [SEP]`. Raison : une même phrase contient des aspects d'avis opposés, il faut dire au modèle *lequel* juger. »
- « **Modèle principal, joint** : un seul encodeur, deux têtes. Une tête tague les aspects, l'autre fait la moyenne des états cachés du segment de l'aspect et prédit sa polarité. Perte = λ × étiquetage + (1 − λ) × polarité. Un seul passage pour toute la tâche, et les deux tâches partagent ce qu'elles apprennent. »
- « **Aspects implicites** : "on a attendu une heure" critique le service sans le nommer. Un modèle de catégories prédit food, service, price, ambience. »
- « **Entraînement** : AdamW, warmup linéaire, learning rate plus fort pour les têtes neuves que pour l'encodeur pré-entraîné, gradient clipping, et je garde la meilleure epoch sur le dev. Seeds fixées, tout est dans un YAML : n'importe quel run se relance en une commande. »

## 4. Résultats · 4:30 – 6:00

**À l'écran** : `results/tables.md`, tableau par tableau.

**À dire**
- « Polarité laptops : TF-IDF fait 60,4 de macro-F1, le transformer **70,9**, intervalle de confiance à 95 % de 67,1 à 74,5. »
- « Un écart ne suffit pas. Je fais un **bootstrap apparié** : on rééchantillonne les mêmes exemples pour les deux systèmes, et on compte combien de fois le transformer perd. p = `[tables.md]`, donc l'écart est significatif. »
- « Extraction laptops : 57,8 de F1 pour la baseline, `[tables.md]` pour le transformer, surtout grâce au rappel sur les termes jamais vus en train. »
- « Bout en bout, aspect et polarité justes : 40,8 pour le pipeline baseline, `[tables.md]` pour le modèle joint. »
- « Sur 3 seeds : `[tables.md]` ± `[tables.md]`. Tout écart plus petit que ça, je ne l'interprète pas. »

## 5. Ablations · 6:00 – 7:00

**À l'écran** : tableau « Ablations ».

**À dire** (une variable changée à la fois, tout le reste identique)
- « Sans l'aspect en entrée : `[tables.md]` points. Preuve que dire au modèle quel aspect juger est indispensable. »
- « Encodeur gelé : `[tables.md]`. Le gain vient du fine-tuning, pas juste des représentations pré-entraînées. »
- « Entraîné sur restaurants, testé sur laptops : `[tables.md]`. Le changement de domaine coûte cher. »
- « Marqueur dans la phrase, ou moyenne du segment au lieu de CLS : `[tables.md]`, donc écart `[significatif / non significatif]`. »

## 6. Analyse d'erreurs · 7:00 – 8:15

**À l'écran** : `summary.md` (tableau des catégories), puis la matrice de confusion dans `analysis.ipynb`, puis 2 lignes de `atsc_errors.csv`.

**À dire**
- « J'ai classé **toutes** les erreurs du test, `[n]` sur laptops, avec des règles : négation, contraste, comparatif, polarités mélangées, frontière du neutre, opinion implicite, aspect jamais vu. »
- « Première cause : le **neutre**, `[part]` des erreurs. Exemple : *"It came with Windows 8 installed"* : c'est une simple mention, le modèle y voit une opinion. »
- « Deuxième : **négation et contraste**. Dans *"not the cheapest, but…"*, le "but" fait passer l'opinion d'un aspect à l'autre. » Lire un exemple : aspect, vérité, prédiction, pourquoi.
- « En extraction, l'erreur principale, ce sont les frontières des termes de plusieurs mots. »
- « Ce qui en découle : augmenter les données avec des négations, et une couche CRF pour les frontières. »

## 7. Démo · 8:15 – 9:45

**À faire, dans l'ordre**
1. Laptops, l'avis du début → **Analyse** : aspects colorés, confiance, temps d'inférence, taille du modèle (barre latérale).
2. « Why this polarity? » sur *screen* : « J'enlève chaque mot et je mesure la chute de probabilité. "dim" pousse vers négatif : on voit ce que le modèle utilise vraiment. »
3. Restaurants : *« The food was delicious but the waiter was rude and we waited an hour. »* → aspects + catégorie implicite *service*.
4. Onglet **Analyse many reviews** → tableau de bord des aspects les plus cités, export CSV.
5. Bouton Analyse avec champ vide → message d'erreur clair.

## 8. Conclusion · 9:45 – 10:00

**À dire**
- « Le transformer bat significativement les baselines sur les trois tâches, dire au modèle quel aspect juger est indispensable, et les erreurs restantes sont le neutre, la négation et le contraste. Tout se reproduit depuis le repo : configs, tests, Docker. »

---

## Questions probables du prof (réponse en une phrase)

- Pourquoi macro-F1 ? → classes déséquilibrées, chaque classe compte pareil.
- Pourquoi un dev séparé ? → choisir l'epoch sans regarder le test.
- Que teste le bootstrap apparié ? → la probabilité que le gain disparaisse si on rééchantillonne les mêmes exemples.
- Comment passe-t-on des sous-tokens aux mots ? → offsets du tokenizer, puis extension aux limites du mot (`decode_tags`).
- Pourquoi les spans de référence pendant l'entraînement du modèle joint ? → la tête de polarité apprend sur des aspects corrects ; au test elle reçoit les spans prédits.
- Limites de l'occlusion ? → une passe par mot (coûteux), et les mots corrélés se compensent.
