# Script de la vidéo · 11 minutes (le sujet demande 10 à 15)

Ce script est écrit comme on parle, avec des phrases simples. Ne le lis pas mot à mot : lis-le deux
ou trois fois, puis dis-le avec tes mots. Le prof pose des questions après, il faut que tu puisses
expliquer chaque phrase.

- 🎬 = ce qu'on montre à l'écran
- 🗣️ = ce qu'on dit
- ⏱️ = le temps à viser

Tous les chiffres viennent de `results/tables.md` (modèle ELECTRA-small, entraîné sur CPU).

### Avant d'enregistrer

1. Lancer la démo : `streamlit run app.py`, choisir **laptops** et **transformer**, cliquer une fois sur Analyse
   pour que le modèle soit chargé.
2. Ouvrir dans des onglets : le repo GitHub, `results/tables.md`, `results/error_analysis/electra-small/atsc_laptops_pair/summary.md`,
   `models/advanced.py`, le README à la section **Design choices**.
3. Zoom du navigateur à 125 %, notifications coupées.
4. Enregistrer avec OBS ou `Win + Alt + R`.

---

## 1. Le problème (⏱️ 0:00 → 0:50)

🎬 La démo. Dans la zone de texte : *« The battery life is amazing but the screen is too dim and support never answered. »* Ne pas encore cliquer.

🗣️
> Bonjour, je vais vous présenter mon projet d'analyse de sentiment par aspect.
>
> Regardez cet avis. Est-ce qu'il est positif ou négatif ? En fait, les deux. Le client adore la batterie,
> il n'aime pas l'écran, et il est fâché contre le support. Si on donne une seule note à tout l'avis, on
> perd exactement l'information utile pour l'entreprise.
>
> Mon système fait donc deux choses : il trouve les aspects dont parle l'avis, ici « battery life »,
> « screen » et « support », et il donne l'opinion sur chacun.

🎬 Cliquer sur **Analyse**. Les aspects s'affichent en couleur.

> Voilà le résultat. Je vais vous montrer comment je l'ai construit, comment je l'ai évalué, et où il se trompe encore.

## 2. Les données (⏱️ 0:50 → 2:00)

🎬 Le README, section **Dataset**, le tableau.

🗣️
> J'utilise le benchmark SemEval 2014, tâche 4. Ce sont des avis en anglais sur des ordinateurs portables
> et sur des restaurants. Chaque aspect est annoté avec sa position exacte dans la phrase et sa polarité :
> positive, négative ou neutre.
>
> On a environ 3 000 phrases d'entraînement par domaine. J'ai pris les deux domaines pour vérifier que
> mes conclusions tiennent sur les deux, et pour mesurer ce qui se passe quand on change de domaine.
>
> J'ai fait trois choix importants dès le départ.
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

## 3. La méthode (⏱️ 2:00 → 4:30)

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

## 4. Les résultats (⏱️ 4:30 → 6:30)

🎬 `results/tables.md`, le premier tableau (polarité).

🗣️
> Voici les résultats sur le test. Pour la polarité, sur les ordinateurs, la meilleure baseline fait
> 60,4 de macro-F1. Le transformer fait **70,9**. Sur les restaurants, on passe de 64,4 à **75,9**.
>
> Mais une différence de score ne suffit pas, il faut savoir si elle est réelle. Entre crochets, c'est
> l'intervalle de confiance à 95 %. Je l'obtiens par bootstrap : je tire au hasard des phrases du test
> mille fois et je recalcule le score. Je tire des phrases entières, pas des aspects un par un, parce que
> les aspects d'une même phrase ne sont pas indépendants.
>
> Et pour comparer deux modèles, je fais un bootstrap **apparié** : les deux modèles sont évalués sur
> exactement les mêmes phrases tirées. Ici p est inférieur à 0,001. Le gain est donc significatif.

🎬 Descendre au tableau **extraction**, puis **end-to-end**.

> Pour trouver les aspects, le gain est encore plus grand : de 57,8 à **82,9** de F1 sur les ordinateurs.
> Le modèle trouve des aspects qu'il n'a jamais vus à l'entraînement : sur les 283 aspects nouveaux du
> test, il en retrouve 193. Une liste de mots, par définition, n'en trouve aucun.
>
> Et sur la tâche complète, où il faut trouver l'aspect **et** sa bonne polarité, on passe de 40,8 à **61,8**
> sur les ordinateurs, et de 57,2 à **69,3** sur les restaurants.

🎬 Remonter aux deux lignes **LLM** du tableau polarité.

> J'ai aussi testé un LLM, Qwen, 1,5 milliard de paramètres, sans aucun entraînement : je lui donne la phrase et
> l'aspect, il répond un mot. Sans exemple, il fait 62. Avec trois exemples dans le prompt, il monte à **76,5** sur
> les ordinateurs : c'est mieux que notre petit modèle. Mais sur les restaurants, il fait 70,4, en dessous de nos 75,9.
> Il faut aussi voir le coût : il est cent fois plus gros, il lui faut un GPU, et il ne sait pas trouver les
> aspects tout seul. Ce que je retiens : les trois exemples font +15 points. Le prompt compte moins que les exemples.

## 5. Les ablations (⏱️ 6:30 → 7:30)

🎬 Le tableau **Ablations** de `results/tables.md`.

🗣️
> Une ablation, c'est changer **un seul** élément et regarder ce que ça coûte. Tout le reste ne bouge pas.
>
> Le résultat le plus fort : si je gèle l'encodeur et que j'entraîne seulement la tête, je perds **26 points**.
> Donc le gain vient vraiment du fine-tuning, pas seulement du pré-entraînement.
>
> Celui qui m'a surpris : si je ne donne pas l'aspect au modèle, je ne perds qu'un point, et ce n'est pas
> significatif. Alors j'ai regardé plus loin. Sur les phrases qui ne contiennent qu'une opinion, savoir quel aspect
> juger ne sert à rien : la réponse est la même pour tous. Sur les 105 aspects des phrases qui mélangent des opinions,
> le modèle qui connaît l'aspect gagne 5,6 points. C'est le bon sens, mais avec seulement 105 exemples, ce n'est pas
> significatif. Je le dis comme ça dans le rapport, sans exagérer.
>
> Pour le modèle joint, le poids entre les deux tâches compte beaucoup. Avec un poids de 0,5, il trouve moins bien
> les aspects que le modèle seul. En mettant 0,8 sur l'étiquetage, on gagne **5 points** sur la tâche complète.
>
> Enfin, avec trois seeds différentes, le score varie de plus ou moins 0,4 point. Donc je n'interprète pas les écarts
> plus petits que ça.

## 6. L'analyse d'erreurs (⏱️ 7:30 → 9:30)

🎬 `results/error_analysis/electra-small/atsc_laptops_pair/summary.md`, le tableau des catégories.

🗣️
> Ensuite, j'ai regardé **toutes** les erreurs du test : 155 erreurs de polarité sur 638 aspects pour les
> ordinateurs. Je les ai classées avec des règles : négation, contraste, comparaison, phrase avec plusieurs
> opinions, frontière du neutre, et aspect jamais vu.
>
> La première cause, c'est le **neutre**, presque un tiers des erreurs. Par exemple : *« This laptop has
> only 2 USB ports »*. L'annotateur dit négatif, à cause du mot « only ». Le modèle dit neutre, parce que
> c'est écrit comme une simple information. Ici, même un humain peut hésiter.
>
> La deuxième cause, c'est la **négation**, 22 % des erreurs. *« Did not enjoy the new Windows 8 »* : le
> modèle voit « enjoy » et répond positif. Il rate le « not ». À l'inverse, dans *« They don't just look
> good »*, il voit « don't » et répond négatif, alors que c'est un compliment.
>
> Troisième cause : les phrases avec **plusieurs opinions**. *« This operating system beats Windows easily »* :
> le système est positif, Windows est négatif, et le modèle inverse les deux.
>
> Pour l'extraction, 42 % des erreurs sont des erreurs de **frontière** : le modèle trouve « battery » au lieu
> de « battery life ». Et en lisant les fausses alertes, j'ai vu que certaines sont de vrais aspects que
> les annotateurs n'ont pas marqués, comme « charging ». Une partie des erreurs vient donc des données.
>
> Cette analyse m'a donné deux idées, que j'ai testées. Et honnêtement, **aucune n'a marché**.
>
> D'abord une couche CRF, qui choisit la meilleure suite d'étiquettes, pour les frontières. Résultat : 82,8 au lieu
> de 82,9, rien ne change. Pourquoi ? Le modèle ne produisait déjà presque jamais de suite invalide. Le vrai problème,
> c'est de savoir si « life » fait partie de l'aspect, et ça, un CRF ne le sait pas.
>
> Ensuite, des exemples avec négation : je prends « the screen is great » et je crée « the screen is not great »,
> étiqueté négatif. Résultat : on **perd** 3 points sur les ordinateurs et 5 sur les restaurants. En regardant les
> erreurs, j'ai compris : le modèle a appris un raccourci, « not » égale négatif. Il se trompe plus souvent sur des
> aspects positifs. Et les vraies négations ne ressemblent pas à mon modèle de phrase.
>
> Un résultat négatif bien expliqué, c'est aussi un résultat : ça montre que la suite, ce sont de meilleures
> données ou un modèle plus gros, pas des règles.

## 7. La démo (⏱️ 9:30 → 10:40)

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

## 8. Conclusion (⏱️ 10:40 → 11:00)

🎬 La page du repo GitHub.

🗣️
> Pour conclure : les transformers battent nettement les baselines sur les trois tâches, et le gain est
> significatif. Le fine-tuning est l'élément clé, et le modèle joint doit donner plus de poids à l'étiquetage.
> Les erreurs restantes viennent surtout du neutre, de la négation et des phrases avec plusieurs opinions. Les deux
> corrections testées, le CRF et les négations générées, n'aident pas, et on a compris pourquoi. Et un LLM avec trois
> exemples est un concurrent sérieux pour la polarité, mais pas pour trouver les aspects.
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
| Pourquoi le modèle joint trouve-t-il moins bien les aspects que le modèle seul (73,6 contre 82,9) ? | Probablement deux raisons : l'encodeur est partagé avec la polarité, et on choisit son époque sur la tâche complète, pas sur l'extraction. Il progressait encore à la 5e époque, donc plus d'époques aideraient. |
| Limites de l'explication par occlusion ? | Un calcul par mot, donc c'est lent ; et si deux mots disent la même chose, enlever l'un ne change presque rien. |
| Que feriez-vous avec plus de temps ? | Plus d'époques pour le modèle joint, régler λ sur la validation, tester sur MAMS (fait pour les phrases à plusieurs opinions), et d'autres langues. |
| Pourquoi le modèle sans aspect fait-il presque aussi bien ? | La plupart des phrases n'ont qu'une opinion : l'aspect ne change rien. La différence n'apparaît que sur les phrases mélangées. |
