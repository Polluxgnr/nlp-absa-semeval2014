# Results (electra-small)

Scores in %, 95% bootstrap CI in brackets. Test sets of SemEval-2014 Task 4.

## Aspect polarity (gold aspects): macro-F1 / accuracy

| System | Laptops macro-F1 | Laptops acc | Restaurants macro-F1 | Restaurants acc |
|---|---|---|---|---|
| Majority class | 23.2 [22.1, 24.3] | 53.4 | 26.3 [25.6, 27.0] | 65.0 |
| VADER on aspect window | 53.0 [48.8, 57.3] | 57.4 | 59.3 [55.9, 62.2] | 66.5 |
| TF-IDF + LR | 60.4 [56.4, 64.4] | 67.4 | 64.4 [60.7, 67.7] | 75.8 |
| **electra-small (sentence, aspect) pair** | – | – | – | – |

**Significance vs TF-IDF + LR (paired bootstrap on macro-F1):**


## Aspect term extraction: exact-match F1 (precision / recall)

| System | Laptops F1 | Laptops P / R | Restaurants F1 | Restaurants P / R |
|---|---|---|---|---|
| Lexicon of training terms | 57.1 [52.9, 60.8] | 65.9 / 50.3 | 69.6 [66.5, 72.8] | 76.3 / 64.0 |
| Feature-based token LR | 57.8 [53.6, 61.8] | 66.0 / 51.4 | 73.2 [70.2, 76.4] | 75.2 / 71.3 |
| electra-small BIO tagger | – | – / – | – | – / – |
| electra-small joint model (tagging head) | – | – / – | – | – / – |

**Significance vs feature-based LR (paired bootstrap on span F1):**


## End-to-end (aspect span + polarity both correct): F1

| System | Laptops | Restaurants |
|---|---|---|
| Pipeline baseline (feature LR → TF-IDF LR) | 40.8 [36.3, 45.3] | 57.2 [54.0, 60.6] |
| electra-small joint model | – | – |