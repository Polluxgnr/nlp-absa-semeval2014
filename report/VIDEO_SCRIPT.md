# Script de la vidéo · 13:32 (le sujet demande 10 à 15 minutes)

> Généré depuis `report/video_plan.yaml` par `python -m scripts.video_plan` : modifiez le YAML, pas ce fichier.

Écrit comme on parle. Ne le lisez pas mot à mot : lisez-le deux ou trois fois, puis dites-le avec vos mots.
Chacun doit pouvoir expliquer chaque phrase, y compris celles de l'autre : le prof peut poser des questions.

- 🎤 qui parle · ⏱️ quand · 🖼️ ce qu'on voit à l'écran (le plan est déjà monté dans `video/shots/`)
- Version imprimable avec une image par plan et de la place pour vos notes : `report/video_script.pdf`.
- La page `video/index.html` montre les mêmes plans avec les images et les clips, dans l'ordre du montage.

## Plans

### 1. Le problème

**⏱️ 0:00 → 0:20 · 🎤 Pollux** · plan `shots/01_intro.mp4`
- 🖼️ animation · titre animé, noms, mots-clés (20 s)

> Bonjour, je suis Pollux, et avec Saty on vous présente notre projet : l'analyse de sentiment par aspect, sur des avis d'ordinateurs portables et de restaurants.

**⏱️ 0:20 → 1:20 · 🎤 Pollux** · plan `shots/02_problem.mp4`
- 🖼️ clip de la démo · demo_01_one_review.mp4 (40 s)
- 🖼️ animation · 4 cartes : aspects jamais vus, négation, plusieurs opinions, aspect implicite (20 s)
_Le clip de la démo, puis l'animation des cas difficiles._

> Prenez cet avis : « la batterie est géniale, mais l'écran est trop sombre et le support n'a jamais répondu ». Positif ou négatif ? Les deux. Une seule note par avis efface justement ce qui intéresse une équipe produit. Notre système fait deux choses : il trouve les aspects dont parle l'avis, ici battery life, screen et support, et il donne l'opinion sur chacun. Vert pour positif, rouge pour négatif. Ce qui rend la tâche difficile : des aspects jamais vus à l'entraînement, des négations, plusieurs opinions dans la même phrase, et des aspects implicites, comme « on a attendu une heure », qui critique le service sans le nommer.

### 2. Les données et la mesure

**⏱️ 1:20 → 2:15 · 🎤 Saty** · plan `shots/03_data.mp4`
- 🖼️ animation · chiffres des données, découpage train / dev / test, accuracy 65 % contre macro-F1 26 (55 s)

> On a pris le benchmark de référence, SemEval 2014 tâche 4 : environ 3 000 phrases d'entraînement par domaine, chaque aspect annoté avec sa position exacte et sa polarité. On aurait pu prendre SemEval 2015 ou 2016, mais 2014 est celui sur lequel tout le monde compare, donc nos chiffres restent comparables à la littérature. Trois décisions dès le départ. Un : 10 % de l'entraînement mis de côté pour la validation. Tous les choix se font dessus, le test n'est lu qu'une fois par expérience. Deux : on a vérifié chaque position annotée contre le texte, parce qu'une erreur ici donnerait de fausses étiquettes sans qu'on le voie. Trois : la métrique. Plus de la moitié des aspects sont positifs. Répondre toujours « positif » donne 53 à 65 % d'accuracy, mais seulement 23 à 26 de macro-F1. On utilise donc le macro-F1, qui donne le même poids aux trois classes.

### 3. Comment on a construit le système

**⏱️ 2:15 → 2:55 · 🎤 Pollux** · plan `shots/04_plan.mp4`
- 🖼️ animation · les 3 étapes (baselines → encodeurs fine-tunés → modèle joint) et les options écartées, barrées (40 s)

> Notre démarche : partir simple, mesurer, puis ajouter de la complexité seulement si elle paie. D'abord des baselines : une liste des aspects vus à l'entraînement, une régression logistique sur les mots voisins, VADER, un TF-IDF, et un LLM sans entraînement. Si un transformer ne les bat pas nettement, il ne vaut pas son coût. Ensuite trois modèles fine-tunés : un étiqueteur pour trouver les aspects, un classifieur pour leur polarité, et un modèle joint qui fait les deux avec un seul encodeur. On a écarté les LSTM et les réseaux sur graphe : avec 3 000 phrases, un encodeur pré-entraîné apprend beaucoup mieux qu'un modèle partant de zéro.

**⏱️ 2:55 → 3:30 · 🎤 Pollux** · plan `shots/05_code_tagging.mp4`
- 🖼️ animation · une phrase étiquetée B-I-O mot par mot, découpage « touch | pad » et positions en caractères (22 s)
- 🖼️ image · code/code_01_encode_tagging.png (13 s)

> Pour trouver les aspects, on étiquette chaque morceau de mot : début d'aspect, intérieur, ou rien. C'est le schéma B-I-O. Le piège, c'est que le tokenizer découpe les mots : « touchpad » devient « touch » et « pad ». On utilise les positions en caractères renvoyées par le tokenizer pour donner la bonne étiquette à chaque morceau, puis on recolle en mots entiers à la sortie. L'alternative, énumérer tous les segments possibles, coûte beaucoup plus cher pour un gain faible sur des aspects de un à trois mots.

**⏱️ 3:30 → 4:10 · 🎤 Pollux** · plan `shots/06_code_joint.mp4`
- 🖼️ animation · schéma animé : texte → encodeur → deux têtes, formule de la perte, or (entraînement) / prédit (test) (26 s)
- 🖼️ image · code/code_03_JointABSA.png (14 s)

> Le modèle joint : un encodeur, deux têtes. La première prédit les étiquettes B-I-O. La seconde fait la moyenne des vecteurs de chaque aspect et prédit sa polarité. La perte est un mélange pondéré des deux, avec un poids lambda. Détail important : pendant l'entraînement, la tête de polarité reçoit les vrais aspects, parce qu'au début les aspects prédits sont faux et elle apprendrait du bruit. Au test, elle reçoit ceux prédits par la première tête. Résultat : un seul passage dans le réseau pour toute la tâche, au lieu de deux modèles en chaîne.

### 4. Entraîner et mesurer proprement

**⏱️ 4:10 → 4:55 · 🎤 Saty** · plan `shots/07_training.mp4`
- 🖼️ animation · config YAML (une ablation = une ligne), courbe du learning rate, courbe dev avec la meilleure époque (45 s)

> L'entraînement suit la recette classique du fine-tuning : AdamW, un learning rate faible pour l'encodeur déjà pré-entraîné, dix fois plus fort pour les têtes qui partent de zéro, un warm-up au début. On garde l'époque qui marche le mieux sur la validation. On a écrit notre propre boucle plutôt que le Trainer de Hugging Face, parce qu'il fallait deux learning rates, une perte jointe et le même code pour quatre tâches. Chaque expérience est un fichier de configuration : une ablation, c'est une seule ligne qui change. On a utilisé deux encodeurs : ELECTRA-small, 14 millions de paramètres, qui tourne sur un portable, et RoBERTa-base, 125 millions, sur un GPU de Colab.

**⏱️ 4:55 → 5:35 · 🎤 Saty** · plan `shots/08_stats.mp4`
- 🖼️ animation · 48 phrases tirées au hasard, histogramme des scores qui se remplit, intervalle de confiance (28 s)
- 🖼️ image · code/code_07_paired_bootstrap.png (12 s)

> Une différence de score ne suffit pas, il faut savoir si elle est réelle. On calcule des intervalles de confiance par bootstrap : on retire au hasard des phrases du test mille fois et on recalcule le score. On tire des phrases entières, pas des aspects un par un, parce que deux aspects de la même phrase ne sont pas indépendants. Pour comparer deux modèles, on fait un bootstrap apparié : les deux sont notés sur les mêmes phrases tirées. Et on a lancé trois seeds : le score bouge de moins d'un point, donc on n'interprète pas les écarts plus petits.

### 5. Résultats

**⏱️ 5:35 → 6:25 · 🎤 Saty** · plan `shots/09_results.mp4`
- 🖼️ animation · barres qui poussent : baseline, ELECTRA, RoBERTa, RoBERTa réglé (36 s)
- 🖼️ animation · le tableau de résultats sur GitHub, ligne RoBERTa encadrée (14 s)

> Les résultats sur le test, avec RoBERTa. Trouver les aspects : de 58 à 84 de F1 sur les ordinateurs, de 73 à 90 sur les restaurants. L'opinion sur chaque aspect : de 60 à 76, et de 64 à 78. La tâche complète, aspect et opinion justes en même temps : de 41 à 65, et de 57 à 74. Tous ces gains sont significatifs, p inférieur à 0,001. Le petit modèle sur CPU garde 93 à 98 % de ces scores avec neuf fois moins de paramètres : c'est lui qui tourne dans la démo.

**⏱️ 6:25 → 7:00 · 🎤 Saty** · plan `shots/10_llm.mp4`
- 🖼️ animation · barres LLM 0 et 3 exemples contre RoBERTa, et ses limites (35 s)

> On s'est demandé si un LLM suffisait. Qwen, 1,5 milliard de paramètres, sans entraînement : 62 sans exemple. Avec trois exemples dans le prompt, 76,5 sur les ordinateurs, autant que RoBERTa, mais 8 points de moins sur les restaurants. Il est douze fois plus gros, il lui faut un GPU, et il ne sait pas trouver les aspects tout seul. On a choisi un modèle ouvert en local plutôt qu'une API commerciale : c'est reproductible, et le sujet interdit de reposer sur des appels d'API.

**⏱️ 7:00 → 7:45 · 🎤 Pollux** · plan `shots/11_tuning.mp4`
- 🖼️ animation · nuage dev / test des 6 réglages, le choix dev et le meilleur test (32 s)
- 🖼️ animation · la grille de réglage sur GitHub, ligne choisie encadrée (13 s)

> Ensuite, on a réglé les hyperparamètres, sur la validation uniquement : trente entraînements. Ça paie là où la recette de départ était mal adaptée : le modèle joint voulait plus d'époques et plus de poids sur l'étiquetage, et passe de 65,5 à 68,6 sur la tâche complète. Mais regardez la polarité sur les ordinateurs : la configuration qui gagne sur la validation fait moins bien sur le test, 75,2 au lieu de 76,3, alors que d'autres points de la grille montent à 79,3. Avec 225 aspects de validation, on ne peut pas départager deux réglages à un point d'écart. Choisir sur le test aurait affiché 79,3. On rapporte 75,2, parce que c'est le chiffre honnête.

### 6. Ce qui compte vraiment

**⏱️ 7:45 → 8:50 · 🎤 Pollux** · plan `shots/12_ablations.mp4`
- 🖼️ animation · encodeur gelé −26 / −50, puis −1,3 en moyenne qui se sépare en phrases à 1 opinion et +18,6 sur les phrases mélangées (50 s)
- 🖼️ image · figures/ablations.png (15 s)

> Les ablations : on change un seul élément et on mesure ce que ça coûte. Le plus fort : si on gèle l'encodeur, on perd 26 points avec le petit modèle et 50 avec RoBERTa. Le gain vient du fine-tuning. Celui qui nous a le plus appris : si on ne dit pas au modèle quel aspect juger, on ne perd qu'un point en moyenne. Ça nous a surpris, alors on a séparé les phrases. Dans une phrase à une seule opinion, tous les aspects ont la même polarité, savoir lequel juger ne sert à rien. Dans les 105 aspects des phrases qui mélangent les opinions, connaître l'aspect vaut 18,6 points, avec p inférieur à 0,001. La moyenne cachait l'effet, parce que ces phrases sont rares dans SemEval. Dernier point : la taille du modèle change le meilleur choix. Avec RoBERTa, faire la moyenne des vecteurs de l'aspect bat le premier token de 3 points.

### 7. Où le modèle se trompe

**⏱️ 8:50 → 9:55 · 🎤 Saty** · plan `shots/13_errors.mp4`
- 🖼️ animation · barres d'erreurs ELECTRA puis RoBERTa par catégorie, et 4 exemples (50 s)
- 🖼️ image · figures/confusion.png (15 s)

> On a classé toutes les erreurs du test, pour les deux modèles : négation, contraste, comparaison, plusieurs opinions, neutre. Puis on les a lues. Le modèle plus gros corrige environ un quart des erreurs de négation et de contraste : « Did not enjoy the new Windows 8 », le petit modèle voit « enjoy » et dit positif, RoBERTa dit négatif. Mais il ne corrige aucune erreur sur le neutre : elles passent de 100 à 110, 39 % de tout ce qui reste. Exemple : « I wanted a computer with great performance ». C'est un souhait, pas un avis, et le modèle dit positif. Parfois c'est l'annotation qui est discutable. Pour l'extraction, presque la moitié des erreurs sont des frontières : « battery » au lieu de « battery life ».

**⏱️ 9:55 → 10:45 · 🎤 Saty** · plan `shots/14_fixes.mp4`
- 🖼️ animation · CRF et augmentation par négation, résultats (36 s)
- 🖼️ image · code/code_04_CRF_decode.png (14 s)

> De cette analyse, on a tiré deux corrections, et honnêtement, aucune n'a marché. Une couche CRF, qu'on a codée nous-mêmes, pour les frontières : entre moins 0,1 et plus 1,2 point, jamais significatif. Le modèle ne produisait déjà presque jamais de suite d'étiquettes invalide ; le vrai problème, c'est de savoir où s'arrête l'aspect. Et des exemples générés avec négation : « the screen is great » devient « the screen is not great », étiqueté négatif. Le petit modèle perd 3 à 5 points : il apprend un raccourci, « not » égale négatif. On le garde dans le rapport, parce qu'un échec bien expliqué dit où chercher ensuite.

### 8. La démo et l'ingénierie

**⏱️ 10:45 → 12:07 · 🎤 Pollux** · plan `shots/15_demo.mp4`
- 🖼️ clip de la démo · demo_02_why_this_polarity.mp4 (22 s)
- 🖼️ clip de la démo · demo_03_restaurants_implicit.mp4 (22 s)
- 🖼️ clip de la démo · demo_04_dashboard.mp4 (30 s)
- 🖼️ clip de la démo · demo_05_empty_input.mp4 (8 s)

> La démo tourne avec le petit modèle, sur le CPU d'un portable : moins d'une seconde par avis. « Pourquoi cette polarité ? » : on retire chaque mot un par un et on mesure la baisse de probabilité. Pour « battery life », enlever « amazing » fait tomber le positif de 99 points : le modèle regarde le bon mot. Pour « screen », aucun mot seul ne change rien, parce que « too » et « dim » portent chacun l'opinion : c'est la limite de cette méthode quand les indices sont redondants. Sur les restaurants, on trouve aussi les catégories implicites : la nourriture positive, le service négatif. Avec plusieurs avis, un tableau de bord des aspects les plus cités, exportable en CSV. Et une entrée vide donne un message clair, pas une erreur. Le tout tourne dans Docker, construit et testé automatiquement à chaque modification du code.

**⏱️ 12:07 → 12:37 · 🎤 Pollux** · plan `shots/16_engineering.mp4`
- 🖼️ animation · le dépôt GitHub et la CI verte (tests + Docker) (30 s)

> Côté ingénierie : chaque expérience est un fichier de configuration, et chaque chiffre du rapport est régénéré par un script, jamais tapé à la main. Il y a 28 tests unitaires, les docstrings sont vérifiées automatiquement, et à chaque push, GitHub construit l'image Docker et vérifie que la démo répond. Les prédictions de chaque expérience sont dans le dépôt : on peut tout revérifier.

### 9. Conclusion

**⏱️ 12:37 → 13:17 · 🎤 Saty** · plan `shots/17_conclusion.mp4`
- 🖼️ animation · les 4 leçons, une par une (40 s)

> Ce qu'on retient. Le fine-tuning d'un encodeur pré-entraîné est l'étape décisive ; les détails d'architecture bougent les scores d'un à trois points. Savoir quel aspect juger compte exactement là où l'analyse par aspect sert. Un modèle plus gros corrige la portée des mots, comme la négation, mais pas la frontière du neutre. La suite logique : extraire aussi les mots d'opinion, pour séparer « mentionné » de « évalué ».

**⏱️ 13:17 → 13:32 · 🎤 Pollux** · plan `shots/18_outro.mp4`
- 🖼️ animation · merci, lien du dépôt (15 s)

> Tout le projet se relance depuis le dépôt : code, données, résultats, rapport et démo. Merci.

## Questions possibles

| Question | Réponse courte |
|---|---|
| Pourquoi le macro-F1 ? | Les classes sont déséquilibrées : l'accuracy récompenserait un modèle qui dit toujours « positif » (53 à 65 % d'accuracy, 23 à 26 de macro-F1). |
| Pourquoi un jeu de validation ? | Pour choisir l'époque et les hyperparamètres sans jamais regarder le test, sinon les scores seraient trop optimistes. |
| Que fait le bootstrap apparié ? | Il note les deux modèles sur les mêmes phrases tirées au hasard, mille fois ; p est la part des tirages où le meilleur perd. |
| Pourquoi tirer des phrases et pas des aspects ? | Deux aspects de la même phrase partagent le contexte : les tirer séparément donne des intervalles trop étroits. |
| Comment passe-t-on des morceaux de mots aux mots ? | Avec les positions en caractères du tokenizer ; à la sortie, on étend chaque segment jusqu'aux limites du mot. |
| Pourquoi donner les vrais aspects à la tête de polarité pendant l'entraînement ? | Au début, les aspects prédits sont faux : la tête apprendrait du bruit. Au test, elle reçoit les aspects prédits. |
| Pourquoi le modèle joint trouve-t-il moins bien les aspects que le modèle seul ? | L'encodeur est partagé et l'époque est choisie sur la tâche complète. En échange, sa polarité est meilleure (80,5 contre 76,3 avec RoBERTa). |
| Pourquoi le modèle sans aspect fait-il presque aussi bien ? | La plupart des phrases n'ont qu'une opinion. Sur les phrases mélangées, l'écart est de 18,6 points. |
| Pourquoi RoBERTa ne corrige-t-il pas le neutre ? | Savoir si une mention est un avis dépend de l'intention et des conventions d'annotation, pas seulement de la compréhension des mots. |
| Pourquoi ne pas utiliser le LLM ? | Il n'égale RoBERTa que sur les laptops, il est 12 fois plus gros, il faut un GPU, et il ne trouve pas les aspects. |
| Pourquoi le CRF n'aide pas ? | Le tagger ne produisait presque jamais de suite invalide ; les erreurs de frontière portent sur l'étendue du terme. |
| Pourquoi pas le Trainer de Hugging Face ? | Il fallait deux learning rates, une perte jointe et une seule boucle pour quatre tâches ; notre boucle fait 40 lignes et on la maîtrise. |
| Limites de l'explication par occlusion ? | Un passage par mot, donc lent ; et si deux mots disent la même chose, en enlever un ne change presque rien. |
| Que feriez-vous avec plus de temps ? | Extraire les mots d'opinion (triplets), évaluer sur MAMS, calibrer les confiances, d'autres langues. |
