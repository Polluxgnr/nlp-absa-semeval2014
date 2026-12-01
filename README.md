# Aspect-Based Sentiment Analysis on SemEval-2014 reviews

[![tests](https://github.com/Polluxgnr/nlp-absa-semeval2014/actions/workflows/tests.yml/badge.svg)](https://github.com/Polluxgnr/nlp-absa-semeval2014/actions/workflows/tests.yml)

Find the aspects a review talks about and the opinion on each one. Pollux Gronier and Saty, NLP course
(B. Dallard), CentraleSupélec AIDAMS. Report: [`report.pdf`](report.pdf). Brief: [`docs/ASSIGNMENT.md`](docs/ASSIGNMENT.md);
where each requirement is met: [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md).

**Contents.** [Overview](#overview) · [Results at a glance](#results-at-a-glance) · [Installation](#installation) ·
[Dataset](#dataset) · [Model Architecture](#model-architecture) · [Design choices](#design-choices) ·
[Training](#training) · [Evaluation](#evaluation) · [Error analysis](#error-analysis) · [Demo](#demo) ·
[Docker](#docker) · [Engineering practices](#engineering-practices) · [Project Structure](#project-structure) ·
[Future Work](#future-work) · [References](#references) · [Résumé en français](#résumé-en-français)

## Overview

Overall sentiment hides what customers think: *"the battery life is amazing but the screen is too dim"* is
neither positive nor negative as a whole. **Aspect-based sentiment analysis (ABSA)** finds the product features a
review talks about (*battery life*, *screen*) and the opinion about each one.

We build and evaluate a complete ABSA system on SemEval-2014 Task 4 (laptop and restaurant reviews), covering
the three sub-problems: **aspect term extraction** (BIO tagging), **aspect polarity** (positive / negative /
neutral for a given aspect) and **end-to-end** ABSA (both at once). Implicit aspects ("we waited an hour" criticises
the *service*) are handled by an aspect-category model, and opinions are aggregated over many reviews in the demo.

We compare non-neural baselines (lexicon, feature tagger, VADER, TF-IDF), a prompted LLM with no fine-tuning, and
fine-tuned transformers: a BIO tagger (optionally with a CRF layer), an aspect-aware sentence-pair classifier, and a
**joint multi-task model** sharing one encoder between extraction and polarity. Every comparison has bootstrap
confidence intervals and a paired significance test; ten ablations and three seeds test the design; every test
error is categorised, and two fixes aimed at the largest error categories (CRF, negation augmentation) are tested.

## Results at a glance

Test sets, %, ELECTRA-small (14M parameters) fine-tuned on CPU. 95% CIs resample test sentences. Full tables:
[`results/tables.md`](results/tables.md); RoBERTa-base (GPU): [`results/tables_roberta-base.md`](results/tables_roberta-base.md).

| Task | Best baseline | Transformer | Gain (p) |
|---|---|---|---|
| Extraction, laptops (span F1) | 57.8 (feature LR) | **82.9** [79.6, 85.9] | +25.1 (<0.001) |
| Extraction, restaurants | 73.2 | **87.2** [85.1, 89.2] | +14.0 (<0.001) |
| Polarity, laptops (macro-F1) | 60.4 (TF-IDF LR) | **70.9** [66.3, 75.4] | +10.6 (<0.001) |
| Polarity, restaurants | 64.4 | **75.9** [72.1, 79.5] | +11.5 (<0.001) |
| End-to-end, laptops (F1) | 40.8 (pipeline) | **61.8** [57.5, 65.9] (joint, λ = 0.8) | +21.0 |
| End-to-end, restaurants | 57.2 | **69.3** [66.3, 72.3] (joint, λ = 0.5) | +12.1 |
| Implicit categories, restaurants | – | detection F1 **88.9**, polarity acc. 86.8 | – |

Prompted LLM (Qwen2.5-1.5B-Instruct, no training, A100) on polarity: 0-shot 61.8 / 62.6, **3-shot 76.5** / 70.4
macro-F1 (laptops / restaurants). With three examples it beats our 14M model on laptops and loses on restaurants.

Three findings worth knowing before reading further:
1. **Fine-tuning is what matters**: freezing the encoder costs 25.7 macro-F1 points.
2. **The joint model needs the right loss weight**: with λ = 0.5 its extraction lags the single-task tagger (73.6 vs
   82.9 on laptops); weighting tagging more (λ = 0.8) lifts extraction to 81.2 and end-to-end F1 from 56.7 to 61.8.
3. **Telling the model which aspect to judge helps where it should, but our test set is too small to prove it**: on the
   105 laptop aspects in sentences mixing opinions, the pair input beats the aspect-blind model by 5.6 macro-F1
   (p = 0.14); on single-opinion sentences the two are equal.
4. **Our two error-driven fixes did not work, and we know why**: a CRF changes extraction by ±0.2 F1 (boundary errors
   are about term extent, not invalid tag sequences); templated negations lower macro-F1 by 3–5 points because the
   model learns "not ⇒ negative".

## Installation

Prerequisites: Python 3.10+ (tested on 3.12), optionally a CUDA GPU or Google Colab, Docker for the container.

```bash
git clone https://github.com/Polluxgnr/nlp-absa-semeval2014.git
cd nlp-absa-semeval2014
pip install -r requirements.txt     # pinned versions used for every result
make data                           # download the SemEval XML and build the splits
make test                           # ruff + 30 unit tests, offline
```

Without `make` (Windows): `python data/scripts/download.py`, `python -m src.preprocessing`, `ruff check .`, `pytest -q`.

## Dataset

**SemEval-2014 Task 4** ([Pontiki et al., 2014](https://aclanthology.org/S14-2004)): English reviews with aspect
terms, character offsets and polarities; restaurants also carry aspect categories. We use the original XML,
mirrored on the Hugging Face Hub (`alexcadillon/SemEval2014Task4`); our counts match the task paper.

| Split | Sentences | With aspects | Aspect terms | Positive | Negative | Neutral | Conflict | Multi-word terms |
|---|---|---|---|---|---|---|---|---|
| Laptops train | 2,741 | 1,342 | 2,133 | 889 | 786 | 417 | 41 | 36.6% |
| Laptops dev | 304 | 146 | 225 | 98 | 80 | 43 | 4 | 38.7% |
| Laptops test | 800 | 422 | 654 | 341 | 128 | 169 | 16 | 44.3% |
| Restaurants train | 2,737 | 1,809 | 3,300 | 1,941 | 721 | 558 | 80 | 25.0% |
| Restaurants dev | 304 | 212 | 393 | 223 | 84 | 75 | 11 | 20.9% |
| Restaurants test | 800 | 606 | 1,134 | 728 | 196 | 196 | 14 | 28.0% |

Preprocessing (`src/preprocessing.py`): every offset is checked against the text (all matched); sentences are
tokenised with character offsets; gold spans become BIO tags, aligned to transformer sub-tokens through the
tokenizer's offset mapping; `conflict` aspects are kept for extraction and dropped from polarity; restaurant
categories give 5 (sentence, category) examples per sentence with a `none` label. 283 of the 654 laptop test
aspects never appear in training, which is what makes extraction hard for lexicon methods.

## Model Architecture

| Component | Model | Idea |
|---|---|---|
| Extraction baseline 1 | `LexiconTagger` | Longest match of training aspect terms, kept only if annotated as aspect in ≥ 30% of their occurrences |
| Extraction baseline 2 | `FeatureTagger` | Token-level logistic regression on word, affix, shape and ±2 window features |
| Polarity baseline 1 | `MajorityClassifier` | Most frequent class |
| Polarity baseline 2 | `VaderWindowClassifier` | VADER compound score of the ±5 words around the aspect |
| Polarity baseline 3 | `TfidfAspectClassifier` | Logistic regression on [TF-IDF(sentence); TF-IDF(aspect window)] |
| Polarity baseline 4 | `scripts/llm_baseline.py` | Instruction-tuned LLM (Qwen2.5-1.5B-Instruct), 0- or 3-shot prompt, no fine-tuning |
| Extraction | `TokenTagger` | Encoder + linear BIO head, optional **CRF** layer (`models/crf.py`, Viterbi decoding) |
| Polarity | `AspectClassifier` | Encoder on `[CLS] sentence [SEP] aspect [SEP]`; CLS or span-mean pooling |
| End-to-end | `JointABSA` | One encoder, two heads: BIO tagging + polarity from the mean of the aspect's sub-tokens; loss = λ·tagging + (1−λ)·polarity |
| Implicit aspects | `AspectClassifier`, 4 classes | `[CLS] sentence [SEP] category [SEP]` → none / negative / neutral / positive |
| Negation augmentation | `src/augmentation.py` | Negated copies of positive single-aspect examples ("is great" → "is not great", label negative) |

Encoders: `google/electra-small-discriminator` (14M parameters, CPU) and `roberta-base` (125M, GPU).

## Design choices

Every decision, the alternative we considered, and the evidence. Ablation names refer to `results/tables.md`.

**Data**

| Decision | Alternative | Why |
|---|---|---|
| Laptops **and** restaurants | One domain | Tests whether conclusions hold twice and measures domain transfer (`cross_domain`, `both_domains`). |
| Original XML, parsed ourselves | A pre-processed copy | Copies drop aspect-free sentences (needed to learn *not* to extract) and disagree on counts. |
| Offsets checked against the text | Trust them | A wrong offset silently produces a wrong label. All matched (`stats.json`). |
| Dev = 10% of train, seed 42 | Choose epochs on test | Anything chosen on the test set inflates the score; the test set is read once per run. |
| `conflict` out of polarity, kept for extraction | 4 classes | 2% of aspects; standard setting, so results are comparable to the literature. |

**Metrics and statistics**

| Decision | Alternative | Why |
|---|---|---|
| **Macro-F1** for polarity | Accuracy | 53–65% of test aspects are positive: always answering "positive" gives 53–65% accuracy but 23–26 macro-F1. |
| Exact-match span F1 | Partial match | The SemEval protocol; "battery" for "battery life" is useless downstream. |
| End-to-end F1 on (span, polarity) | Sub-tasks only | It is what a user experiences. |
| CIs resampling **sentences** | Resampling aspects | Aspects of one sentence share context and are not independent; per-aspect resampling makes intervals too narrow. |
| Paired bootstrap | Overlapping CIs | Both systems are scored on the same resampled sentences, removing the variance of which sentences are hard (Koehn, 2004). |
| 3 seeds for the main model | One run | Main model: 71.3 ± 0.4 macro-F1; smaller differences are not interpreted. |

**Models**

| Decision | Alternative | Why (evidence) |
|---|---|---|
| Fine-tuned pretrained encoders | LSTM from scratch, frozen features | 3,000 sentences cannot teach language; frozen encoder loses 25.7 points (`frozen`). |
| ELECTRA-small (CPU) / RoBERTa-base (GPU) | BERT-base | Strongest model of its size for a CPU budget; RoBERTa-base is the usual ABSA reference. |
| BIO tagging, labels via offset mapping | Span enumeration | Simple, handles multi-word terms; offsets make labels exact at character level. |
| Optional CRF layer | Softmax per token | 42% of extraction errors are boundary errors; a CRF scores whole tag sequences (`*_crf`). |
| (sentence, aspect) pair | Sentence only, inline markers | Inline markers are significantly worse (−3.2, p = 0.04); aspect-blind loses 5.6 on mixed-opinion sentences, nothing elsewhere. |
| CLS pooling | Span pooling | Span pooling −1.1, not significant (`span_pool`): attention already gathers the aspect's context. |
| Joint model, λ = 0.8 for laptops | Pipeline; λ = 0.5 | One encoder pass for the whole task; λ = 0.8 gains 5.1 end-to-end F1 over λ = 0.5. |
| Teacher forcing for the polarity head | Train on predicted spans | Early predicted spans are mostly wrong; the head would learn noise. |
| Unweighted loss | Class weights | Class weights cost 3.7 macro-F1 (p = 0.04): they trade precision on frequent classes for little recall. |
| Category model for implicit aspects | Ignore them | Opinions about "service" without the word are common in restaurant reviews. |
| Narrow negation augmentation (positive → negative only) | Flip every polarity | "not great" is reliably negative; "not bad" is not reliably positive. 39 / 100 clean examples. |

**Training**

| Decision | Why |
|---|---|
| AdamW, weight decay 0.01 | Standard for fine-tuning transformers. |
| Encoder LR 1e-4 (ELECTRA-small) / 2e-5 (RoBERTa), heads 10× higher | Each model's original fine-tuning recipe; heads start random and need larger steps. |
| 10% linear warmup, then linear decay | Stops the first large gradients from a random head from damaging pretrained weights. |
| 5 epochs, best dev epoch kept | CPU budget; single-task dev curves flatten after epoch 4, the joint model still improves at 5. |
| Gradient clipping 1.0, dropout 0.1, batch 16, max length 128 | Common defaults; the longest sentence is 91 sub-tokens, so nothing is truncated. |
| Fixed seeds, YAML config, `--set` overrides | Any result is reproduced with one command; an ablation differs from the main run by one key. |

## Training

```bash
make baselines                                            # all baselines, both domains
python -m src.training --config configs/config.yaml       # one run (default: polarity, laptops)
python -m src.training --set task=joint domain=restaurants tag_loss_weight=0.8
python -m src.training --set task=ate use_crf=true        # tagger with CRF
python -m src.training --set augment_negation=true        # polarity with negation augmentation
make experiments                                          # whole suite on CPU (ELECTRA-small)
python -m scripts.llm_baseline --domain laptops --shots 3 # prompted LLM baseline (GPU recommended)
```

On a GPU, open `notebooks/colab_train.ipynb` in Google Colab, upload the project archive
(`git archive --format=zip -o absa-semeval2014.zip --prefix=absa-semeval2014/ HEAD`) and *Run all*: it runs the
LLM baselines and the full suite with RoBERTa-base, then downloads `results_roberta.zip`.
Each run writes `config.yaml`, `metrics.json` and `test_predictions.jsonl` (plus `model.pt` for the models the demo
uses) to `results/runs/<encoder>/<run>/`.

## Evaluation

```bash
make tables                                               # -> results/tables.md, results/summary.json
python -m scripts.error_analysis --run results/runs/electra-small/atsc_laptops_pair
python -m scripts.error_analysis --run results/runs/electra-small/joint_laptops --ate
```

Ablations (laptops polarity, macro-F1, Δ vs main, paired bootstrap p):

| Variant | macro-F1 | Δ | p |
|---|---|---|---|
| Main: pair input, CLS pooling | 70.9 | – | – |
| Sentence only (aspect not given) | 69.7 | −1.3 | 0.28 |
| Aspect marked inline | 67.8 | −3.2 | 0.04 |
| Span pooling | 69.8 | −1.1 | 0.28 |
| Frozen encoder | 45.3 | −25.7 | <0.001 |
| Class-weighted loss | 67.2 | −3.7 | 0.04 |
| Trained on restaurants only | 70.8 | −0.2 | 0.46 |
| Trained on both domains | 72.1 | +1.1 | 0.71 (not better) |
| Negation augmentation (+39 examples) | 68.1 | −2.8 | n.s. (restaurants: 71.2, −4.7) |

Extraction with a CRF layer: 82.8 vs 82.9 F1 (laptops), 87.4 vs 87.2 (restaurants): no change.

## Error analysis

`scripts/error_analysis.py` categorises **every** test error with reproducible rules (a primary category plus all
matching tags), writes a CSV per run for manual review and a summary with examples
([`results/error_analysis/`](results/error_analysis/)).

| Polarity errors (primary category) | Laptops (155 of 638) | Restaurants (180 of 1,120) |
|---|---|---|
| Neutral boundary (gold or prediction neutral) | 31.6% | 28.3% |
| Negation near the aspect | 21.9% | 15.0% |
| Several opinions in the sentence | 16.8% | 26.7% |
| Contrast ("but", "however") | 14.2% | 14.4% |
| Comparative ("than", "better") | 7.1% | 5.0% |
| Implicit opinion (no sentiment word nearby) | 4.5% | 7.2% |

Examples: *"This laptop has only 2 USB ports"* (gold negative, predicted neutral: the opinion is in "only");
*"Did not enjoy the new Windows 8"* (predicted positive: the negation is missed); *"this operating system beats Windows
easily"* (the two aspects' polarities are swapped). In extraction, 42% of errors are **boundary** errors ("battery"
for "battery life"), and some "false positives" are plausible aspects the annotators did not mark ("charging",
"presses"). These categories motivated the CRF layer and the negation augmentation. Neither helped: with
augmentation, negation-tagged errors went from 34 to 37 (laptops) and positive aspects predicted negative from 27 to 35.

## Demo

```bash
streamlit run app.py
```

Analyse one review (aspects highlighted by polarity, confidence bars, occlusion word importance, inference time and
model size) or many at once (aggregated aspect dashboard, CSV export). Invalid input gets a clear message.
Without trained weights the demo falls back to the baseline pipeline.

## Docker

```bash
docker build -t nlp-project .
docker run -p 8501:8501 nlp-project
```

Open http://localhost:8501. Trained `model.pt` files present in `results/runs/` are copied into the image.

## Engineering practices

* **Reproducibility**: pinned `requirements.txt`, fixed seeds, every run's config saved next to its metrics,
  dev/test separation, results regenerated by scripts (`make tables`), never edited by hand.
* **Quality gates**: `ruff` lint and 28 unit tests (preprocessing, metrics against scikit-learn, CRF against brute
  force, forward passes on a tiny offline BERT) run on every push in GitHub Actions; `pre-commit` hooks locally.
* **Code**: type hints and docstrings everywhere, comments that explain *why*, small modules with one job,
  configuration over code edits, a CLI per script.
* **Delivery**: Dockerfile with a CPU PyTorch build and a health check; the demo degrades to baselines.

## Project Structure

```
nlp-absa-semeval2014/
├── data/
│   ├── raw/                  original SemEval-2014 XML
│   ├── processed/            train/dev/test JSON lines + stats.json
│   └── scripts/download.py
├── models/
│   ├── baseline.py           lexicon & feature taggers, majority, VADER, TF-IDF classifiers
│   ├── advanced.py           TokenTagger (+CRF), AspectClassifier, JointABSA, encoding helpers
│   ├── crf.py                linear-chain CRF: forward algorithm and Viterbi
│   └── utils.py              seeding, tokenisation with offsets, BIO <-> spans
├── src/
│   ├── preprocessing.py      XML parsing, dev split, task views, statistics
│   ├── augmentation.py       negation augmentation
│   ├── training.py           config-driven fine-tuning for atsc / ate / joint / acsa
│   ├── evaluation.py         metrics, sentence-level bootstrap, paired significance tests
│   └── inference.py          ABSAPipeline, occlusion explanations, aggregation
├── scripts/                  run_baselines, run_experiments, llm_baseline, make_tables, error_analysis
├── notebooks/                exploration, analysis, colab_train
├── configs/config.yaml       default hyperparameters (any key overridable)
├── report/                   report source (HTML), figures, build script, video script
├── report.pdf                the technical report
├── docs/                     ASSIGNMENT.md (the brief), REQUIREMENTS.md (requirement → file)
├── tests/test_model.py       28 offline unit tests
├── results/                  metrics, predictions, tables, error analysis (generated)
├── .github/workflows/        CI: ruff + pytest
├── app.py                    Streamlit demo
├── Dockerfile · Makefile · pyproject.toml · .pre-commit-config.yaml · requirements.txt
└── README.md
```

## Future Work

* Larger encoders (DeBERTa-v3) and domain-adapted pretraining on unlabeled reviews.
* Tune λ of the joint model per domain on dev, and train it longer (still improving at epoch 5).
* Opinion-term extraction (ASTE triplets) so the system says *why* an aspect is positive.
* A larger test of the aspect-input effect on mixed-opinion sentences (e.g. MAMS, built for that purpose).
* Calibrate the confidence scores shown in the demo; cross-lingual ABSA (SemEval-2016, 8 languages).

## References

1. Pontiki et al. (2014). SemEval-2014 Task 4: Aspect Based Sentiment Analysis. SemEval.
2. Hutto & Gilbert (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. ICWSM.
3. Lafferty, McCallum & Pereira (2001). Conditional Random Fields. ICML.
4. Lample et al. (2016). Neural Architectures for Named Entity Recognition. NAACL.
5. Tang et al. (2016). Effective LSTMs for Target-Dependent Sentiment Classification. COLING.
6. Wang et al. (2016). Attention-based LSTM for Aspect-level Sentiment Classification. EMNLP.
7. Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers. NAACL.
8. Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv.
9. Clark et al. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators. ICLR.
10. Sun, Huang & Qiu (2019). Utilizing BERT for ABSA via Constructing Auxiliary Sentence. NAACL.
11. Xu et al. (2019). BERT Post-Training for Review Reading Comprehension and ABSA. NAACL.
12. Li et al. (2019). Exploiting BERT for End-to-End Aspect-based Sentiment Analysis. W-NUT.
13. Zhang, Li & Song (2019). Aspect-based Sentiment Classification with Aspect-specific GCNs. EMNLP.
14. Jiang et al. (2019). A Challenge Dataset and Effective Models for ABSA (MAMS). EMNLP.
15. Zhang et al. (2023). Sentiment Analysis in the Era of Large Language Models: A Reality Check. arXiv.
16. Koehn (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP.
17. Zeiler & Fergus (2014). Visualizing and Understanding Convolutional Networks (occlusion). ECCV.

## Résumé en français

**Sujet** : pour chaque avis, trouver les aspects cités (*battery life*, *waiter*) et l'opinion sur chacun.
**Données** : SemEval-2014, avis laptops et restaurants. **Résultats** : les transformers battent nettement les
baselines sur les trois tâches (extraction +25 et +14 points, polarité +11 et +12, bout en bout +21 et +12), avec des
gains significatifs (p < 0,001). Le fine-tuning est l'élément clé (encodeur gelé : −26 points). Le modèle joint a
besoin de plus de poids sur l'étiquetage (λ = 0,8 : +5 points en bout en bout). Les erreurs restantes viennent surtout
du neutre, de la négation et des phrases à plusieurs opinions. Le CRF ne change rien et l'augmentation par
négation fait baisser le score (le modèle apprend « not ⇒ négatif ») : deux résultats négatifs que nous expliquons.
Un LLM de 1,5 milliard de paramètres, sans entraînement, avec trois exemples, atteint 76,5 de macro-F1 sur laptops.
Les justifications de chaque choix sont dans la section [Design choices](#design-choices) ; le script de la vidéo est
dans [`report/VIDEO_SCRIPT.md`](report/VIDEO_SCRIPT.md).
