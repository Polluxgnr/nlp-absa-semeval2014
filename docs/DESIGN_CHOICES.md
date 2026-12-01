# Design choices

Every decision in the project, the alternatives considered, and why we chose as we did.
Where an experiment tests the choice, the ablation is named (results in [`results/tables.md`](../results/tables.md)).

## Data

| Decision | Alternatives | Why |
|---|---|---|
| SemEval-2014 Task 4, laptops **and** restaurants | One domain only | Two domains let us measure domain transfer (`cross_domain`, `both_domains` ablations) and check that conclusions hold on both. |
| Original XML, parsed ourselves | A pre-processed copy (SetFit, ASTE) | Third-party copies drop sentences without aspects (needed to learn *not* to extract) and disagree on counts. Our counts match the official paper. |
| Offsets checked against the text | Trust them | A wrong offset would silently produce a wrong label. All offsets matched (`stats.json → offset_checks`). |
| Dev = 10% of train, seed 42 | Use the test set to pick epochs | Choosing anything on the test set inflates the reported score. The test set is read once per run, at the end. |
| `conflict` removed from polarity, kept for extraction | 4-class polarity | It is 2% of aspects, the standard setting in the ABSA literature (comparability), and a conflict aspect is still an aspect. |

## Metrics and statistics

| Decision | Alternatives | Why |
|---|---|---|
| **Macro-F1** as the main polarity metric | Accuracy | 53–65% of test aspects are positive: always answering "positive" gets 53–65% accuracy but 23–26 macro-F1. Macro-F1 weighs the rare neutral and negative classes equally. |
| Exact-match span F1 for extraction | Token-level F1, partial match | Exact match is the SemEval protocol; a half-found "battery" for "battery life" is useless downstream. |
| End-to-end F1 on (span, polarity) pairs | Report the sub-tasks only | It is what a user of the system experiences: both the aspect and its opinion must be right. |
| 95% bootstrap CIs, **resampling sentences** | Resample aspects; no CI | Aspects of one sentence share context, so they are not independent; resampling them separately gives intervals that are too narrow. |
| Paired bootstrap test between systems | Compare two CIs | Both systems are scored on the *same* resampled sentences, which removes the variance due to which sentences are hard (Koehn, 2004). |
| 3 seeds for the main model | One run | Fine-tuning varies with the seed; differences smaller than the seed spread are not interpreted. |

## Baselines

| Decision | Why |
|---|---|
| Start with baselines | The rubric asks for at least 2; they also show whether a transformer is worth its cost. |
| Lexicon tagger with a precision filter (≥ 30% of occurrences annotated as aspects) | Without the filter, frequent words like "it" or "price" in non-aspect uses flood the output. |
| Feature tagger = per-token logistic regression on ±2 word windows | A CRF-like model without a sequence layer: strong, fast, and interpretable. |
| VADER on a ±5-word window | Tests a rule-based lexicon without training; the window makes it aspect-aware. |
| TF-IDF of the sentence + of the aspect window | The window block is what lets two aspects of the same sentence get different predictions. |

## Models

| Decision | Alternatives | Why (and evidence) |
|---|---|---|
| Pretrained transformer encoders | LSTM / CNN from scratch | 3,000 training sentences are too few to learn language from scratch; pretraining brings it. `frozen` ablation measures how much comes from fine-tuning. |
| ELECTRA-small on CPU, RoBERTa-base on GPU | BERT-base everywhere | ELECTRA-small (14M) is the strongest model of its size and trains on a laptop CPU; RoBERTa-base (125M) is the usual strong reference for ABSA. |
| BIO tagging for extraction | Span enumeration | Standard, simple, handles multi-word terms; sub-tokens labelled through the tokenizer's offset mapping so labels are exact. |
| (sentence, aspect) **pair** input for polarity | Sentence only; inline markers | One sentence often has opposite opinions. `sentence_only` ablation shows the cost of not telling the model which aspect; `marker` tests the alternative encoding. |
| CLS pooling by default, span pooling tested | Only one | Span pooling (`span_pool` ablation) focuses on the aspect's own tokens; CLS lets attention gather context from the whole pair. |
| **Joint multi-task model** | Pipeline of two separate models | One encoder pass instead of two, shared knowledge between tasks. Compared to the separate tagger and classifier in the tables. |
| Teacher forcing for the polarity head | Train on predicted spans | Early predicted spans are mostly wrong; learning polarity from them would be noise. |
| Category model for implicit aspects | Ignore them | "We waited an hour" criticises the service without naming it; restaurants annotate categories, so it can be learned. |

## Training

| Decision | Why |
|---|---|
| AdamW, weight decay 0.01 | Standard for transformer fine-tuning. |
| Encoder LR 1e-4 (ELECTRA-small) / 2e-5 (RoBERTa), heads 10× higher | Values from each model's original fine-tuning recipe; heads start random and need larger steps. |
| 10% linear warmup then linear decay | Prevents the first large gradients from a random head from damaging pretrained weights. |
| 5 epochs, best dev epoch kept | A CPU budget. Dev curves (`notebooks/analysis.ipynb`) gain little after epoch 4 for the single-task models; the joint model is still improving at epoch 5 (dev E2E F1 57.0 → 58.5), so it would benefit from more epochs on a GPU. Keeping the best epoch acts as early stopping. |
| Gradient clipping at 1.0, dropout 0.1, batch 16, max length 128 | Common defaults; the longest sentence is 91 sub-tokens, so 128 never truncates. |
| Fixed seeds, YAML configs, `--set` overrides | Any result is reproduced with one command; ablations differ from the main run by one key only. |

## Analysis, demo, engineering

| Decision | Why |
|---|---|
| Rule-based error categories with a primary category and tags | Reproducible counts over every error (rubric: 100+), while tags keep co-occurring causes (negation *and* contrast). |
| Occlusion explanations in the demo | Model-agnostic and faithful by construction: it measures the model's own change in probability when a word is removed. Attention weights are not reliable explanations. |
| Baseline fallback in the demo | The demo runs even without trained weights (e.g. a fresh Docker build). |
| Unit tests with a tiny random BERT | Tests run offline in seconds and cover preprocessing, metrics, baselines and every model's forward pass. |
| Pinned requirements, CPU PyTorch in Docker, CI (ruff + pytest) | Same versions as the reported results; a smaller image; every push is checked. |
