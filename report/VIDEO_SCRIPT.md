# Script de la vidéo · 11 minutes 20 (le sujet demande 10 à 15)

Ce script est écrit comme on parle, avec des phrases simples. Ne le lisez pas mot à mot : lisez-le deux
ou trois fois, puis dites-le avec vos mots. Le prof peut poser des questions après : chacun doit pouvoir
expliquer chaque phrase, même celles de l'autre.

**Deux voix.** Pollux et Saty alternent par section (indiqué dans chaque titre). Chacun dit « je » pour ce
qu'il présente et « on » pour le projet. Changer de voix toutes les 1 à 2 minutes rend la vidéo plus vivante.

**Support.** Les diapositives `report/slides.pdf` (13 pages) servent de fil conducteur ; on passe sur la démo,
le code ou le rapport quand le script l'indique.

- 🎬 = ce qu'on montre à l'écran
- 🗣️ = ce qu'on dit
- ⏱️ = le temps à viser
- 🎤 = qui parle
- 🖥️ = la diapositive

Tous les chiffres viennent de `results/tables_roberta-base.md` (RoBERTa-base, GPU) et de `results/tables.md`
(ELECTRA-small, CPU). Le rapport (`report.pdf`) contient les mêmes chiffres.

### Avant d'enregistrer

0. Ouvrir `report/slides.pdf` en plein écran (diapositive 1).
1. Lancer la démo : `streamlit run app.py`, choisir **laptops** et **transformer**, cliquer une fois sur Analyse
   pour que le modèle soit chargé.
2. Ouvrir dans des onglets : le repo GitHub, `report.pdf` (tableaux 2, 3 et 4, figure 4), `results/tables_roberta-base.md`,
   `models/advanced.py`, le README à la section **Design choices**.
3. Zoom du navigateur à 125 %, notifications coupées.
4. Enregistrer avec OBS ou `Win + Alt + R`.

---

## 1. Le problème (⏱️ 0:00 → 0:50) · 🎤 Pollux

🖥️ Diapositive 2.

🎬 La démo. Dans la zone de texte : *« The battery life is amazing but the screen is too dim and support never answered. »* Ne pas encore cliquer.

🗣️
> Bonjour, je suis Pollux, et avec Saty on va vous présenter notre projet d'analyse de sentiment par aspect.
>
> Regardez cet avis. Est-ce qu'il est positif ou négatif ? En fait, les deux. Le client adore la batterie,
> il n'aime pas l'écran, et il est fâché contre le support. Si on donne une seule note à tout l'avis, on
> perd exactement l'information utile pour l'entreprise.
>
> Notre système fait donc deux choses : il trouve les aspects dont parle l'avis, ici « battery life »,
> « screen » et « support », et il donne l'opinion sur chacun.

🎬 Cliquer sur **Analyse**. Les aspects s'affichent en couleur.

> Voilà le résultat. Je vais vous montrer comment je l'ai construit, comment je l'ai évalué, et où il se trompe encore.

## 2. Les données (⏱️ 0:50 → 2:00) · 🎤 Saty

🖥️ Diapositive 3.

🎬 Le README, section **Dataset**, le tableau.

🗣️
> On utilise le benchmark SemEval 2014, tâche 4. Ce sont des avis en anglais sur des ordinateurs portables
> et sur des restaurants. Chaque aspect est annoté avec sa position exacte dans la phrase et sa polarité :
> positive, négative ou neutre.
>
> On a environ 3 000 phrases d'entraînement par domaine. J'ai pris les deux domaines pour vérifier que
> mes conclusions tiennent sur les deux, et pour mesurer ce qui se passe quand on change de domaine.
>
> On a fait trois choix importants dès le départ.
>
> Premièrement, j'ai réservé 10 % de l'entraînement comme jeu de validation. C'est lui qui me sert à
> choisir les réglages. Le jeu de test, je ne le regarde qu'une seule fois, à la fin. Sinon, je
> choisirais sans le vouloir ce qui marche sur le test, et mes scores seraient trop optimistes.
>
> Deuxièmement, j'ai vérifié que chaque position annotée correspond bien au mot dans le texte. Ici tout
> correspondait, mais une erreur à ce niveau aurait donné de fausses étiquettes sans qu'on le voie.
>
> Troisièmement, la métrique. Plus de la moitié des aspects sont positifs. Un modèle qui répond toujours
> « positif » a donc plus de 50 % d'accuracy, mais il ne sert à rien. C'est pour ça que j'utilise le
> **macro-F1** : il donne le même poids aux trois classes, donc le modèle doit aussi réussir le négatif et le neutre.

## 3. La méthode (⏱️ 2:00 → 4:30) · 🎤 Pollux

🖥️ Diapositives 4 et 5.

🎬 Le README, section **Model Architecture**.

🗣️
> J'ai commencé simple, avec des baselines. Pour trouver les aspects : une liste des aspects vus à
> l'entraînement, et un classifieur par régression logistique sur les mots voisins. Pour la polarité :
> VADER, un dictionnaire de mots positifs et négatifs appliqué autour de l'aspect, et un TF-IDF avec
> régression logistique. Ces baselines sont importantes : si un gros modèle ne fait pas mieux qu'elles,
> il ne vaut pas son coût.

🎬 Ouvrir `models/advanced.py` sur la fonction `encode_tagging`.

> Ensuite les transformers. Pour trouver les aspects, je classe chaque token : début d'aspect, intérieur
> d'aspect, ou rien. C'est l'étiquetage B-I-O.
>
> La difficulté ici, c'est que le tokenizer coupe les mots en morceaux. « touchpad » peut devenir « touch »
> et « pad ». J'utilise donc les positions en caractères que donne le tokenizer pour mettre la bonne
> étiquette sur chaque morceau. Et à la sortie, je recolle les morceaux pour retrouver des mots entiers.

🎬 Descendre à `encode_aspects`.

> Pour la polarité, je donne au modèle deux choses : la phrase, et l'aspect à juger. Pourquoi ? Parce que
> dans « great battery but dim screen », la même phrase contient un avis positif et un avis négatif. Il
> faut dire au modèle **quel** aspect regarder. Je le vérifie d'ailleurs avec une ablation, juste après.

🎬 Descendre à la classe `JointABSA`.

> Mon modèle principal est un modèle **joint**. Il y a un seul encodeur, et deux têtes au-dessus. La
> première trouve les aspects. La deuxième prend la moyenne des vecteurs de l'aspect et donne sa
> polarité. On entraîne les deux en même temps, avec une perte qui additionne les deux tâches. L'avantage :
> un seul passage dans le modèle pour faire toute la tâche, et les deux tâches apprennent ensemble.
>
> Pour les restaurants, j'ai aussi un modèle pour les aspects implicites. Par exemple « on a attendu une
> heure » critique le service, sans écrire le mot « service ».

🎬 Ouvrir le README, section **Design choices**, tableau **Training**.

> Pour l'entraînement, j'ai suivi les bonnes pratiques du fine-tuning. Un learning rate faible pour
> l'encodeur, parce qu'il est déjà pré-entraîné et qu'on ne veut pas lui faire oublier ce qu'il sait. Un
> learning rate plus fort pour les têtes, qui partent de zéro. Un warmup au début pour éviter les gros
> gradients. Et je garde la meilleure époque sur la validation.
>
> Tout est dans un fichier de configuration, avec des seeds fixées. N'importe quel résultat se relance
> avec une seule commande. Et chaque choix est justifié dans ce tableau du README.

## 4. Les résultats (⏱️ 4:30 → 6:30) · 🎤 Saty

🖥️ Diapositives 6 et 7.

🎬 `report.pdf`, tableau 2.

🗣️
> J'ai entraîné chaque modèle avec deux encodeurs. Un petit, ELECTRA-small, 14 millions de paramètres, qui tourne sur
> mon ordinateur. Et un plus gros, RoBERTa-base, 125 millions, sur un GPU de Google Colab. Les deux utilisent
> exactement le même code : seule la configuration change.
>
> Pour la polarité, sur les ordinateurs, la meilleure baseline fait 60,4 de macro-F1. RoBERTa fait **76,3**. Sur les
> restaurants, on passe de 64,4 à **78,4**.
>
> Mais une différence de score ne suffit pas, il faut savoir si elle est réelle. Entre crochets, c'est l'intervalle de
> confiance à 95 %. Je l'obtiens par bootstrap : je tire au hasard des phrases du test mille fois et je recalcule le
> score. Je tire des phrases entières, pas des aspects un par un, parce que les aspects d'une même phrase ne sont pas
> indépendants. Pour comparer deux modèles, je fais un bootstrap **apparié** : les deux sont évalués sur les mêmes
> phrases tirées. Ici p est inférieur à 0,001 : le gain est significatif.
>
> Pour trouver les aspects, on passe de 57,8 à **84,2** de F1 sur les ordinateurs, et à **90,2** sur les restaurants.
> Une liste de mots ne peut pas trouver un aspect jamais vu ; le transformer, si. Et sur la tâche complète, trouver
> l'aspect **et** sa polarité, on passe de 40,8 à **65,5**, et de 57,2 à **74,2**.
>
> Le petit modèle garde entre 93 et 98 % de ces scores, avec neuf fois moins de paramètres. Sur CPU, c'est un très
> bon compromis.

🎬 Les deux lignes **LLM** du tableau.

> J'ai aussi testé un LLM, Qwen, 1,5 milliard de paramètres, sans aucun entraînement : je lui donne la phrase et
> l'aspect, il répond un mot. Sans exemple, il fait 62. Avec trois exemples dans le prompt, il monte à **76,5** sur
> les ordinateurs : autant que RoBERTa. Mais sur les restaurants, il reste 8 points en dessous. Il est douze fois
> plus gros, et il ne sait pas trouver les aspects tout seul. Ce que je retiens : les trois exemples valent 15 points.

## 5. Les ablations (⏱️ 6:30 → 8:00) · 🎤 Pollux

🖥️ Diapositive 8.

🎬 `report.pdf`, tableau 3 et figure 3.

🗣️
> Une ablation, c'est changer **un seul** élément et regarder ce que ça coûte. Je les ai faites avec les deux
> encodeurs, et c'est là que ça devient intéressant, parce que certaines conclusions changent avec la taille.
>
> Le résultat le plus fort : si je gèle l'encodeur et que j'entraîne seulement la tête, je perds 26 points avec le
> petit modèle, et **50** avec RoBERTa, qui tombe presque au niveau de « toujours positif ». Le gain vient du
> fine-tuning.
>
> Celui qui m'a le plus appris : si je ne donne pas l'aspect au modèle, je ne perds qu'un point en moyenne. Au début,
> ça m'a surpris. Alors j'ai séparé les phrases. Dans une phrase avec une seule opinion, tous les aspects ont la même
> polarité : savoir lequel juger ne sert à rien. Mais sur les 105 aspects des phrases qui mélangent les opinions,
> RoBERTa qui connaît l'aspect gagne **18,6 points**, avec p inférieur à 0,001. C'est exactement là que l'analyse par
> aspect sert. La moyenne le cachait, parce que ces phrases sont rares dans SemEval.
>
> Autre chose qui change avec la taille : avec RoBERTa, faire la moyenne des vecteurs de l'aspect marche mieux que le
> premier token, plus 3 points. La tête de polarité du modèle joint fait justement ça, et elle atteint **80,5**, notre
> meilleur score de polarité.
>
> Pour le modèle joint, le poids entre les deux tâches compte : 0,8 aide le petit modèle, mais pas RoBERTa. Il faut
> donc le régler pour chaque encodeur. Et avec trois seeds, le score varie de moins d'un point : je n'interprète pas
> les écarts plus petits.

## 6. L'analyse d'erreurs (⏱️ 8:00 → 9:50) · 🎤 Saty

🖥️ Diapositives 9 et 10.

🎬 `report.pdf`, tableau 4 et figure 4.

🗣️
> Ensuite, j'ai classé **toutes** les erreurs du test, pour les deux modèles : 335 erreurs de polarité pour le petit,
> 281 pour RoBERTa. Je les classe avec des règles : négation, contraste, comparaison, phrase avec plusieurs opinions,
> frontière du neutre.
>
> Et la comparaison est très parlante. Le gros modèle corrige environ un quart des erreurs de négation et de
> contraste. Par exemple *« Did not enjoy the new Windows 8 »* : le petit modèle voit « enjoy » et répond positif,
> RoBERTa répond négatif. Pareil pour *« They don't just look good »*, qui est un compliment.
>
> Mais il ne corrige **aucune** erreur sur le neutre : elles passent de 100 à 110, c'est maintenant 39 % des erreurs.
> Le modèle voit une opinion là où l'aspect est juste mentionné. Par exemple : *« I wanted a computer with great
> performance »*. C'est un souhait, pas un avis, mais le modèle répond positif. Et parfois c'est l'annotation qui est
> discutable : *« there is no SD card slot »* est annoté neutre.
>
> Ce qui résiste aussi : les comparaisons. *« This operating system beats Windows easily »* : les deux modèles disent
> que Windows est positif. Ils voient la comparaison, pas qui la perd.
>
> Pour l'extraction, presque la moitié des erreurs sont des erreurs de **frontière** : « battery » au lieu de
> « battery life ». Le gros modèle ne les corrige pas non plus.
>
> Cette analyse m'a donné deux idées, que j'ai testées. Et honnêtement, **aucune n'a marché**. D'abord une couche CRF,
> codée nous-mêmes, pour les frontières : entre −0,1 et +1,2 point, jamais significatif. Le modèle ne produisait déjà
> presque jamais de suite d'étiquettes invalide ; le vrai problème, c'est de savoir si « life » fait partie de
> l'aspect. Ensuite des exemples avec négation : je transforme « the screen is great » en « the screen is not great »,
> étiqueté négatif. Le petit modèle **perd** 3 à 5 points : il apprend un raccourci, « not » égale négatif. RoBERTa ne
> tombe pas dans le piège, mais ne gagne rien non plus.
>
> Un résultat négatif bien expliqué, c'est aussi un résultat : la suite, ce sont de meilleures données, pas des règles.

## 7. La démo (⏱️ 9:50 → 10:50) · 🎤 Pollux

🖥️ Diapositive 12, puis la démo.

🎬 Retour sur la démo. Faire les actions dans cet ordre.

🗣️ (en faisant)
1. > On reprend l'avis du début. Chaque aspect est coloré selon son opinion, avec la confiance du modèle.
   > En haut, le temps de calcul, et à gauche la taille du modèle.
2. 🎬 Dans « Why this polarity? », choisir **screen**.
   > Ici je montre pourquoi le modèle a dit négatif pour « screen ». J'enlève chaque mot un par un et je
   > regarde de combien la probabilité baisse. Le mot « dim » est celui qui compte le plus. C'est logique.
3. 🎬 Passer sur **restaurants**, choisir l'exemple *« The food was delicious but the waiter was rude and we waited an hour. »*
   > Sur les restaurants, on trouve « food » et « waiter », et en plus la catégorie implicite « service ».
4. 🎬 Onglet **Analyse many reviews**, cliquer.
   > Et avec plusieurs avis, on obtient un tableau de bord : les aspects les plus cités et leur opinion.
   > C'est ce qu'une équipe produit utiliserait vraiment.
5. 🎬 Revenir au premier onglet, vider la zone de texte, cliquer sur Analyse.
   > Si le texte est vide, le modèle ne plante pas : il affiche un message clair.

## 8. Conclusion (⏱️ 10:50 → 11:20) · 🎤 Saty, puis Pollux pour le mot de la fin

🖥️ Diapositive 13.

🎬 La page du repo GitHub.

🗣️
> Pour conclure : les transformers battent nettement les baselines sur les trois tâches, et le gain est
> significatif. Le fine-tuning est l'élément clé. Donner l'aspect au modèle est essentiel dans les phrases à plusieurs
> opinions. Un modèle plus gros corrige les erreurs de portée, comme la négation, mais pas la frontière du neutre :
> c'est la vraie difficulté qui reste. Et un LLM avec trois exemples est un concurrent sérieux pour la polarité, mais
> pas pour trouver les aspects.
>
> Tout le projet se relance depuis le repo : configuration, tests, Docker et intégration continue. Merci.

---

## Questions que le prof peut poser

| Question | Réponse courte |
|---|---|
| Pourquoi le macro-F1 ? | Les classes sont déséquilibrées : l'accuracy récompenserait un modèle qui dit toujours « positif ». |
| Pourquoi un jeu de validation ? | Pour choisir l'époque et les réglages sans regarder le test. |
| Que fait le bootstrap apparié ? | Il compare deux modèles sur les mêmes phrases tirées au hasard, et compte combien de fois le meilleur perd. |
| Pourquoi tirer des phrases et pas des aspects ? | Les aspects d'une même phrase partagent le contexte, ils ne sont pas indépendants. |
| Comment passe-t-on des morceaux de mots aux mots ? | Avec les positions en caractères du tokenizer, puis on étend jusqu'aux limites du mot. |
| Pourquoi donner les vrais aspects à la tête de polarité pendant l'entraînement ? | Au début, les aspects prédits sont faux : la tête apprendrait du bruit. Au test, elle reçoit les aspects prédits. |
| Pourquoi le modèle joint trouve-t-il moins bien les aspects que le modèle seul (77,7 contre 84,2 avec RoBERTa) ? | L'encodeur est partagé avec la polarité, et on choisit son époque sur la tâche complète, pas sur l'extraction. En échange, sa polarité est meilleure (80,5 contre 76,3). |
| Limites de l'explication par occlusion ? | Un calcul par mot, donc c'est lent ; et si deux mots disent la même chose, enlever l'un ne change presque rien. |
| Que feriez-vous avec plus de temps ? | Plus d'époques pour le modèle joint, régler λ sur la validation, tester sur MAMS (fait pour les phrases à plusieurs opinions), et d'autres langues. |
| Pourquoi le modèle sans aspect fait-il presque aussi bien ? | La plupart des phrases n'ont qu'une opinion : l'aspect ne change rien. Sur les phrases mélangées, l'écart est de 18,6 points avec RoBERTa. |
| Pourquoi RoBERTa ne corrige-t-il pas le neutre ? | Décider si une mention est un avis dépend de l'intention (souhait, fait, plainte) et des conventions d'annotation, pas seulement de la langue. Plus de pré-entraînement n'aide pas. |
| Le LLM fait aussi bien que RoBERTa, pourquoi ne pas l'utiliser ? | Seulement sur les laptops ; il est 12 fois plus gros, il faut un GPU, et il ne sait pas extraire les aspects. |
| Pourquoi le CRF n'aide pas ? | Le softmax ne produisait presque jamais de suite invalide. Les erreurs de frontière portent sur l'étendue du terme, pas sur la cohérence des étiquettes. |
