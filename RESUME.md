# Résumé du projet

**Sujet** : analyse de sentiment par aspect (ABSA). Pour un avis client, trouver chaque aspect cité
(*battery life*, *waiter*) et l'opinion sur chacun (positive, négative, neutre).
**Données** : SemEval-2014 Task 4, avis laptops et restaurants en anglais (≈ 3 000 phrases d'entraînement par domaine).
**Type** : projet individuel du cours NLP (B. Dallard). Détails techniques complets : [README.md](README.md).

## Ce que fait le système

| Tâche | Entrée → sortie | Modèle principal |
|---|---|---|
| Extraction des aspects | phrase → segments `battery life`, `screen` | étiquetage B-I-O sur un transformer |
| Polarité d'un aspect | (phrase, aspect) → positive / négative / neutre | transformer en paire `[CLS] phrase [SEP] aspect [SEP]` |
| Bout en bout | phrase → (aspect, polarité) | modèle **joint** : un encodeur, deux têtes |
| Aspects implicites | phrase → catégories food / service / price / ambience + polarité | transformer en paire (phrase, catégorie) |

## Comment on l'a fait, et pourquoi

| Choix | Raison |
|---|---|
| Baselines d'abord (lexique, régression logistique, VADER, TF-IDF) | Savoir ce qu'un modèle simple fait déjà ; un transformer doit les battre pour être justifié |
| Dev = 10 % du train, test utilisé une seule fois | Choisir les hyperparamètres sans surestimer les scores |
| Macro-F1 comme métrique principale | Classes déséquilibrées (53 % de positifs) ; l'accuracy favoriserait la classe majoritaire |
| Alignement des étiquettes par les *offsets* du tokenizer | Les mots sont découpés en sous-tokens ; il faut des spans exacts au caractère près |
| Entrée en paire phrase / aspect | Une phrase contient souvent des aspects d'avis opposés |
| Modèle joint multi-tâche | Un seul passage pour toute la tâche ; extraction et polarité partagent l'encodeur |
| AdamW, warmup, LR plus fort sur les têtes, meilleure epoch sur le dev | Recette standard de fine-tuning, évite le surapprentissage |
| Seeds fixées, configs YAML, tests, Docker | Tout run se reproduit en une commande |
| IC bootstrap à 95 % + bootstrap apparié | Dire si un écart est réel ou du bruit |
| Ablations à une variable | Mesurer ce que chaque choix apporte |
| Analyse de toutes les erreurs par catégories | Comprendre pourquoi le modèle se trompe et quoi améliorer |

## Résultats (test, %, ELECTRA-small sur CPU)

| | Laptops | Restaurants |
|---|---|---|
| Extraction, meilleure baseline (F1) | 57,8 | 73,2 |
| Extraction, transformer | **82,9** | **87,2** |
| Polarité, meilleure baseline (TF-IDF, macro-F1) | 60,4 | 64,4 |
| Polarité, transformer | **70,9** | **75,9** |
| Bout en bout, pipeline baseline (F1) | 40,8 | 57,2 |
| Bout en bout, modèle joint | **56,7** | voir `results/tables.md` |

Tous les gains du transformer sont significatifs (bootstrap apparié, p < 0,001).
Erreurs de polarité (laptops) : 155 sur 638 aspects, surtout le neutre (32 %), la négation (22 %) et les
phrases à plusieurs opinions (17 %). Détails : [`results/tables.md`](results/tables.md),
[`results/error_analysis/`](results/error_analysis/), choix justifiés : [`docs/DESIGN_CHOICES.md`](docs/DESIGN_CHOICES.md).

## Livrables

| Livrable | Où |
|---|---|
| Code | `models/`, `src/`, `scripts/` |
| Démo Streamlit | `streamlit run app.py` |
| Docker | `docker build -t nlp-project . && docker run -p 8501:8501 nlp-project` |
| Tests | `pytest -q` (21 tests) |
| Notebooks | `notebooks/exploration.ipynb`, `analysis.ipynb`, `colab_train.ipynb` |
| Plan du rapport | `report/REPORT_OUTLINE.md` |
| Script de la vidéo (10 min) | `report/VIDEO_SCRIPT.md` |
| Justification des choix | `docs/DESIGN_CHOICES.md` |
