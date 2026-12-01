# Aspect-Based Sentiment Analysis on SemEval-2014 reviews

> Résumé en français : [RESUME.md](RESUME.md)

## Overview

Overall sentiment hides what customers actually think: *"the battery life is amazing but the screen is too dim"*
is neither positive nor negative as a whole. **Aspect-based sentiment analysis (ABSA)** finds the product
features a review talks about (*battery life*, *screen*) and the opinion expressed about each one.

This project builds and evaluates a complete ABSA system on the SemEval-2014 Task 4 laptop and restaurant
reviews. It covers the three sub-problems of the task:

1. **Aspect term extraction (ATE)**: find the aspect spans, framed as BIO token tagging.
2. **Aspect term sentiment classification (ATSC)**: polarity (positive / negative / neutral) of each aspect.
3. **End-to-end ABSA**: both at once, evaluated on (span, polarity) pairs.

Implicit aspects (an opinion about *food* or *service* without naming it) are handled by an **aspect category**
model on the restaurant data, and opinions are **aggregated across many reviews** in the demo dashboard.

We compare non-neural baselines (lexicon matching, a feature-based tagger, VADER, TF-IDF + logistic regression)
with transformer models: a BIO tagger, an aspect-aware sentence-pair classifier, and a **joint multi-task model**
whose single encoder feeds a tagging head and a span-pooled polarity head. Seven ablations, three seeds, bootstrap
confidence intervals, paired significance tests and a categorised analysis of every test error complete the study.

## Installation

Prerequisites: Python 3.10+ (tested on 3.12), optionally a CUDA GPU (or Google Colab), Docker for the container.

```bash
git clone <your-repo-url> absa-semeval2014
cd absa-semeval2014
pip install -r requirements.txt
python data/scripts/download.py      # original SemEval XML files -> data/raw
python -m src.preprocessing          # -> data/processed/*.jsonl + stats.json
pytest -q                            # 21 unit tests, offline
ruff check .                         # lint
```

## Dataset

**SemEval-2014 Task 4** ([Pontiki et al., 2014](https://aclanthology.org/S14-2004)), English reviews with aspect
terms, character offsets and polarities; restaurants also have aspect categories. Files are the original XML,
mirrored on the Hugging Face Hub (`alexcadillon/SemEval2014Task4`). A 10% dev split is carved from train (seed 42).

| Split | Sentences | With aspects | Aspect terms | Positive | Negative | Neutral | Conflict | Multi-word terms |
|---|---|---|---|---|---|---|---|---|
| Laptops train | 2,741 | 1,342 | 2,133 | 889 | 786 | 417 | 41 | 36.6% |
| Laptops dev | 304 | 146 | 225 | 98 | 80 | 43 | 4 | 38.7% |
| Laptops test | 800 | 422 | 654 | 341 | 128 | 169 | 16 | 44.3% |
| Restaurants train | 2,737 | 1,809 | 3,300 | 1,941 | 721 | 558 | 80 | 25.0% |
| Restaurants dev | 304 | 212 | 393 | 223 | 84 | 75 | 11 | 20.9% |
| Restaurants test | 800 | 606 | 1,134 | 728 | 196 | 196 | 14 | 28.0% |

Preprocessing: offsets are checked against the text (and repaired when off), sentences are tokenised with
character offsets, gold spans are converted to BIO tags (for transformers, aligned to sub-tokens through the
tokenizer's offset mapping). `conflict` aspects are kept for extraction but dropped from polarity tasks, as in
most ABSA work. Restaurant categories give 5 (sentence, category) examples per sentence with a `none` label.

## Model Architecture

| Component | Model | Idea |
|---|---|---|
| ATE baseline 1 | `LexiconTagger` | Longest match of training aspect terms, kept only if annotated as aspect in ≥30% of their occurrences |
| ATE baseline 2 | `FeatureTagger` | Token-level logistic regression on word, affix, shape and ±2 window features |
| ATSC baseline 1 | `MajorityClassifier` | Most frequent class |
| ATSC baseline 2 | `VaderWindowClassifier` | VADER compound score of the ±5 words around the aspect |
| ATSC baseline 3 | `TfidfAspectClassifier` | Logistic regression on [TF-IDF(sentence); TF-IDF(aspect window)] |
| ATE | `TokenTagger` | Pretrained encoder + linear BIO head; sub-token predictions mapped back to word-aligned spans |
| ATSC | `AspectClassifier` | Encoder on `[CLS] sentence [SEP] aspect [SEP]`; CLS or span-mean pooling; linear head |
| End-to-end | `JointABSA` | One encoder, two heads: BIO tagging + polarity from the mean of the aspect's sub-tokens; loss = λ·tagging + (1−λ)·polarity |
| Implicit aspects | `AspectClassifier` (4 classes) | `[CLS] sentence [SEP] category [SEP]` → none / negative / neutral / positive |

Encoders: `google/electra-small-discriminator` (14M parameters, CPU runs) and `roberta-base` (125M, GPU runs).
Hyperparameters (`configs/config.yaml`, justified in [`docs/DESIGN_CHOICES.md`](docs/DESIGN_CHOICES.md)): AdamW, encoder LR 1e-4 (ELECTRA-small) / 2e-5 (RoBERTa), heads 10× higher,
10% linear warmup then linear decay, batch 16, max length 128, gradient clipping 1.0, 5 epochs with the best dev
epoch kept. Learning rates follow the encoders' original fine-tuning recipes; the dev curves in
`notebooks/analysis.ipynb` justify the epoch count.

## Training

```bash
python -m scripts.run_baselines                            # all baselines, both domains
python -m src.training --config configs/config.yaml        # one run (defaults: ATSC, laptops)
python -m src.training --set task=joint domain=restaurants model_name=roberta-base
python -m scripts.run_experiments --profile local          # full suite on CPU (ELECTRA-small)
python -m scripts.run_experiments --profile colab          # full suite on GPU (RoBERTa-base)
```

On Colab, open `notebooks/colab_train.ipynb` and *Run all*. Every run writes `config.yaml`, `metrics.json`,
`test_predictions.jsonl` (and `model.pt` for the models used by the demo) to `results/runs/<encoder>/<run>/`.

## Evaluation

* **ATE**: exact-match span precision, recall, F1 (a partially found term counts as wrong).
* **ATSC**: accuracy and **macro-F1** (the main metric, because the classes are imbalanced and neutral is rare).
* **End-to-end**: F1 on (span, polarity) pairs.
* **Uncertainty**: 95% percentile bootstrap CIs (1,000 resamples of test *sentences*, because aspects of one
  sentence are not independent) and a **paired bootstrap** test for every comparison; 3 seeds for the main model.

```bash
python -m scripts.make_tables --tag electra-small          # -> results/tables.md
python -m scripts.error_analysis --run results/runs/electra-small/atsc_laptops_pair
python -m scripts.error_analysis --run results/runs/electra-small/joint_laptops --ate
```

Main results (test, %, ELECTRA-small on CPU; 95% CIs resample test sentences):

| | Laptops | Restaurants |
|---|---|---|
| **Extraction** (span F1): lexicon / feature LR | 57.1 / 57.8 | 69.6 / 73.2 |
| **Extraction**: transformer BIO tagger | **82.9** [79.6, 85.9] | **87.2** [85.1, 89.2] |
| **Polarity** (macro-F1): majority / VADER / TF-IDF LR | 23.2 / 53.0 / 60.4 | 26.3 / 59.3 / 64.4 |
| **Polarity**: transformer (sentence, aspect) pair | **70.9** [66.3, 75.4] | **75.9** [72.1, 79.5] |
| **End-to-end** (F1): feature LR → TF-IDF LR pipeline | 40.8 | 57.2 |
| **End-to-end**: joint transformer | **56.7** [52.3, 61.1] | see tables |

Every transformer gain over the best baseline is significant (paired bootstrap, p < 0.001).
Full tables with ablations, seeds and significance tests: [`results/tables.md`](results/tables.md).

Error analysis ([`results/error_analysis/`](results/error_analysis/)): on laptops, 155 polarity errors out of
638 aspects; 31.6% sit on the neutral boundary, 21.9% involve a negation, 16.8% occur in sentences mixing
opinions. 42% of extraction errors are boundary errors (e.g. "battery" instead of "battery life"), and part of
the "false positives" are plausible aspects the annotators did not mark ("charging", "presses").

The reasoning behind every design decision: [`docs/DESIGN_CHOICES.md`](docs/DESIGN_CHOICES.md).

## Demo

```bash
streamlit run app.py
```

Analyse one review (aspects highlighted by polarity, confidence bars, occlusion-based word importance,
inference time and model size) or many reviews at once (aggregated aspect dashboard, CSV export).
Without trained weights the demo falls back to the baseline pipeline.

## Docker

```bash
docker build -t nlp-project .
docker run -p 8501:8501 nlp-project
```

Then open http://localhost:8501. Trained `model.pt` files present in `results/runs/` are copied into the image.

## Project Structure

```
absa-semeval2014/
├── data/
│   ├── raw/                 original SemEval-2014 XML
│   ├── processed/           train/dev/test JSON lines + stats.json
│   └── scripts/download.py
├── models/
│   ├── baseline.py          lexicon & feature taggers, majority, VADER, TF-IDF classifiers
│   ├── advanced.py          TokenTagger, AspectClassifier, JointABSA + encoding helpers
│   └── utils.py             seeding, tokenisation with offsets, BIO <-> spans
├── src/
│   ├── preprocessing.py     XML parsing, dev split, task views, statistics
│   ├── training.py          config-driven fine-tuning for atsc / ate / joint / acsa
│   ├── evaluation.py        metrics, bootstrap CIs, paired significance tests
│   └── inference.py         ABSAPipeline, occlusion explanations, aggregation
├── scripts/                 run_baselines, run_experiments, make_tables, error_analysis
├── notebooks/               exploration, analysis, colab_train
├── configs/config.yaml       default hyperparameters (every key can be overridden)
├── docs/DESIGN_CHOICES.md    why each decision was made
├── report/                   report outline and video script
├── tests/test_model.py       21 offline unit tests
├── .github/workflows/        CI: ruff + pytest on every push
├── pyproject.toml            lint and test configuration
├── results/                 metrics, predictions, tables, error analysis
├── app.py                   Streamlit demo
├── Dockerfile
├── requirements.txt
└── README.md
```

## Future Work

* Larger encoders (DeBERTa-v3-large) and domain-adapted pretraining on unlabeled reviews.
* A CRF layer or span-based extraction to cut boundary errors on multi-word terms.
* Explicit opinion-term extraction (ASTE triplets) to explain *why* an aspect is positive.
* Contrastive data augmentation for negation and comparatives, the largest error categories.
* Cross-lingual ABSA (SemEval-2016 has 8 languages) and calibration of the confidence scores.

## References

* Pontiki et al. (2014). SemEval-2014 Task 4: Aspect Based Sentiment Analysis. SemEval.
* Hutto & Gilbert (2014). VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. ICWSM.
* Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers. NAACL.
* Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv.
* Clark et al. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators. ICLR.
* Sun, Huang & Qiu (2019). Utilizing BERT for ABSA via Constructing Auxiliary Sentence. NAACL.
* Xu et al. (2019). BERT Post-Training for Review Reading Comprehension and ABSA. NAACL.
* Li et al. (2019). Exploiting BERT for End-to-End Aspect-based Sentiment Analysis. W-NUT.
* Tang et al. (2016). Effective LSTMs for Target-Dependent Sentiment Classification. COLING.
* Wang et al. (2016). Attention-based LSTM for Aspect-level Sentiment Classification. EMNLP.
* Zhang, Li & Song (2019). Aspect-based Sentiment Classification with Aspect-specific GCNs. EMNLP.
* Koehn (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP.
* Zeiler & Fergus (2014). Visualizing and Understanding Convolutional Networks (occlusion). ECCV.
