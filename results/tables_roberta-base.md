# Results (roberta-base)

Scores in %, 95% bootstrap CI in brackets (1,000 resamples of test sentences). Test sets of SemEval-2014 Task 4.

## Aspect polarity (gold aspects): macro-F1 / accuracy

| System | Laptops macro-F1 | Laptops acc | Restaurants macro-F1 | Restaurants acc |
|---|---|---|---|---|
| Majority class | 23.2 [21.7, 24.6] | 53.4 | 26.3 [25.3, 27.2] | 65.0 |
| VADER on aspect window | 53.0 [48.1, 57.6] | 57.4 | 59.3 [55.0, 63.2] | 66.5 |
| TF-IDF + LR | 60.4 [55.3, 65.1] | 67.4 | 64.4 [60.6, 68.1] | 75.8 |
| **roberta-base (sentence, aspect) pair** | 76.3 [72.3, 80.5] | 80.1 | 78.4 [74.6, 82.0] | 86.2 |
| roberta-base joint model (polarity head, gold spans) | 80.5 | – | 79.7 | – |
| LLM Qwen2.5-1.5B-Instruct, 0-shot prompt (no fine-tuning) | 61.8 [57.6, 65.8] | 73.7 | 62.6 [59.1, 66.5] | 81.1 |
| LLM Qwen2.5-1.5B-Instruct, 3-shot prompt (no fine-tuning) | 76.5 [72.4, 80.1] | 79.9 | 70.4 [66.4, 74.0] | 81.1 |
| roberta-base pair + negation augmentation | 76.5 [72.3, 80.6] | 80.6 | 78.9 [75.3, 82.6] | 86.2 |

**Significance vs TF-IDF + LR (paired bootstrap on macro-F1):**

- laptops: Δ = +15.9 points, p = <0.001
- restaurants: Δ = +14.0 points, p = <0.001

## Ablations (laptops, aspect polarity)

| Variant | macro-F1 | accuracy | Δ macro-F1 vs main | p (main better) |
|---|---|---|---|---|
| Main: (sentence, aspect) pair, CLS pooling | 76.3 [72.3, 80.5] | 80.1 | – | – |
| No aspect given (sentence only) | 75.0 [70.6, 79.1] | 78.7 | -1.3 | 0.268 |
| Aspect marked inline <t>…</t> | 78.1 [73.8, 82.2] | 81.5 | +1.8 | 0.892 |
| Span pooling instead of CLS | 79.3 [75.2, 83.3] | 82.9 | +3.0 | 0.981 |
| Frozen encoder (heads only) | 26.2 [22.8, 29.3] | 34.2 | -50.1 | <0.001 |
| Class-weighted loss | 77.0 [72.8, 81.0] | 80.9 | +0.7 | 0.718 |
| Trained on restaurants only (cross-domain) | 75.3 [70.8, 79.6] | 79.9 | -1.0 | 0.304 |
| Trained on laptops + restaurants | 75.5 [71.0, 79.9] | 79.9 | -0.8 | 0.343 |

Aspect given vs not, split by sentence type (laptops):

| Subset | n aspects | pair macro-F1 | sentence-only macro-F1 | Δ | p |
|---|---|---|---|---|---|
| mixed opinions | 105 | 69.1 | 50.5 | +18.6 | <0.001 |
| single opinion | 533 | 77.5 | 80.1 | -2.6 | 0.908 |

Seed variance of the main model (3 seeds): macro-F1 = 77.3 ± 0.9

## Aspect term extraction: exact-match F1 (precision / recall)

| System | Laptops F1 | Laptops P / R | Restaurants F1 | Restaurants P / R |
|---|---|---|---|---|
| Lexicon of training terms | 57.1 [52.9, 60.8] | 65.9 / 50.3 | 69.6 [66.5, 72.8] | 76.3 / 64.0 |
| Feature-based token LR | 57.8 [53.6, 61.8] | 66.0 / 51.4 | 73.2 [70.2, 76.4] | 75.2 / 71.3 |
| roberta-base BIO tagger | 84.2 [80.9, 87.2] | 84.7 / 83.8 | 90.2 [88.4, 92.0] | 89.8 / 90.6 |
| roberta-base BIO tagger + CRF | 85.4 [82.5, 88.0] | 84.9 / 85.9 | 90.1 [88.4, 92.0] | 89.0 / 91.2 |
| roberta-base joint model (tagging head) | 77.7 [74.3, 80.9] | 75.7 / 79.8 | 85.2 [83.1, 87.2] | 82.3 / 88.3 |

**Significance vs feature-based LR (paired bootstrap on span F1):**

- laptops: Δ = +26.5 points, p = <0.001
- restaurants: Δ = +17.0 points, p = <0.001

## End-to-end (aspect span + polarity both correct): F1

| System | Laptops | Restaurants |
|---|---|---|
| Pipeline baseline (feature LR → TF-IDF LR) | 40.8 [36.3, 45.3] | 57.2 [54.0, 60.6] |
| roberta-base joint model | 65.5 [61.2, 69.7] | 74.2 [71.3, 77.2] |
| ablation: tagging loss weight 0.8 (laptops) | 64.0 [59.8, 68.0] | – |

## Implicit aspects: category sentiment (restaurants)

Category detection F1 92.1 (P 94.4, R 89.9); polarity accuracy on correctly detected categories 92.1.