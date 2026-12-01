# Results (electra-small)

Scores in %, 95% bootstrap CI in brackets (1,000 resamples of test sentences). Test sets of SemEval-2014 Task 4.

## Aspect polarity (gold aspects): macro-F1 / accuracy

| System | Laptops macro-F1 | Laptops acc | Restaurants macro-F1 | Restaurants acc |
|---|---|---|---|---|
| Majority class | 23.2 [21.7, 24.6] | 53.4 | 26.3 [25.3, 27.2] | 65.0 |
| VADER on aspect window | 53.0 [48.1, 57.6] | 57.4 | 59.3 [55.0, 63.2] | 66.5 |
| TF-IDF + LR | 60.4 [55.3, 65.1] | 67.4 | 64.4 [60.6, 68.1] | 75.8 |
| **electra-small (sentence, aspect) pair** | 70.9 [66.3, 75.4] | 75.7 | 75.9 [72.1, 79.5] | 83.9 |
| electra-small joint model (polarity head, gold spans) | 70.1 | – | 74.0 | – |

**Significance vs TF-IDF + LR (paired bootstrap on macro-F1):**

- laptops: Δ = +10.6 points, p = <0.001
- restaurants: Δ = +11.5 points, p = <0.001

## Ablations (laptops, aspect polarity)

| Variant | macro-F1 | accuracy | Δ macro-F1 vs main | p (main better) |
|---|---|---|---|---|
| Main: (sentence, aspect) pair, CLS pooling | 70.9 [66.3, 75.4] | 75.7 | – | – |
| No aspect given (sentence only) | 69.7 [64.6, 74.0] | 74.1 | -1.3 | 0.275 |

## Aspect term extraction: exact-match F1 (precision / recall)

| System | Laptops F1 | Laptops P / R | Restaurants F1 | Restaurants P / R |
|---|---|---|---|---|
| Lexicon of training terms | 57.1 [52.9, 60.8] | 65.9 / 50.3 | 69.6 [66.5, 72.8] | 76.3 / 64.0 |
| Feature-based token LR | 57.8 [53.6, 61.8] | 66.0 / 51.4 | 73.2 [70.2, 76.4] | 75.2 / 71.3 |
| electra-small BIO tagger | 82.9 [79.6, 85.9] | 82.7 / 83.2 | 87.2 [85.1, 89.2] | 86.0 / 88.4 |
| electra-small BIO tagger + CRF | – | – / – | – | – / – |
| electra-small joint model (tagging head) | 73.6 [69.7, 77.3] | 72.4 / 74.9 | 82.9 [80.7, 85.3] | 79.6 / 86.5 |

**Significance vs feature-based LR (paired bootstrap on span F1):**

- laptops: Δ = +25.1 points, p = <0.001
- restaurants: Δ = +14.0 points, p = <0.001

## End-to-end (aspect span + polarity both correct): F1

| System | Laptops | Restaurants |
|---|---|---|
| Pipeline baseline (feature LR → TF-IDF LR) | 40.8 [36.3, 45.3] | 57.2 [54.0, 60.6] |
| electra-small joint model | 56.7 [52.3, 61.1] | 69.3 [66.3, 72.3] |