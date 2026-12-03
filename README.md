# Aspect-Based Sentiment Analysis on SemEval-2014 reviews

[![tests](https://github.com/Polluxgnr/nlp-absa-semeval2014/actions/workflows/tests.yml/badge.svg)](https://github.com/Polluxgnr/nlp-absa-semeval2014/actions/workflows/tests.yml)

Pollux Gronier and Saty · NLP course (B. Dallard), CentraleSupélec AIDAMS · option 7 of the
[brief](docs/ASSIGNMENT.md).

A review like *"the battery life is amazing but the screen is too dim"* is neither positive nor negative. What a
product team wants to know is **which features people talk about and what they think of each one**. That is
aspect-based sentiment analysis (ABSA), and this repository is a complete system for it: data pipeline, baselines,
fine-tuned transformers, a joint model, statistics, error analysis, a demo, a report and the material for the video.

**Deliverables**

| Deliverable (brief) | Where | Status |
|---|---|---|
| Code repository | this repo | done, CI green |
| Interactive demo (Streamlit) | [`app.py`](app.py) · `streamlit run app.py` | done |
| Technical report (PDF, 5–10 pages) | [`report.pdf`](report.pdf) (source [`report/report.html`](report/report.html)) | done |
| Video presentation, 10–15 min, emailed to the teacher | slides [`report/slides.pdf`](report/slides.pdf) · script [`report/VIDEO_SCRIPT.md`](report/VIDEO_SCRIPT.md) | **to record** (see [Video](#video)) |
| Docker | [`Dockerfile`](Dockerfile), built and health-checked in CI | done |

**Contents.** [Results in one table](#results-in-one-table) · [Start here (Saty)](#start-here-saty) ·
[The brief, point by point](#the-brief-point-by-point) · [Installation](#installation) · [Dataset](#dataset) ·
[How the system works](#how-the-system-works) · [Design choices](#design-choices) · [Training and tuning](#training-and-tuning) ·
[Evaluation](#evaluation) · [Ablations](#ablations) · [Error analysis](#error-analysis) · [Demo](#demo) ·
[Docker](#docker) · [Engineering practices](#engineering-practices) · [Project structure](#project-structure) ·
[What we did not do](#what-we-did-not-do-and-what-could-come-next) · [Video](#video) · [Questions to expect](#questions-to-expect) ·
[References](#references) · [Résumé en français](#résumé-en-français)

## Results in one table

Test sets of SemEval-2014, in %. Laptops / restaurants. Every fine-tuned score beats the best non-LLM baseline with
p < 0.001 (paired bootstrap over sentences). Full tables: [`results/tables_roberta-base.md`](results/tables_roberta-base.md),
[`results/tables.md`](results/tables.md) (ELECTRA-small).

| Task | Best baseline | ELECTRA-small (14M, CPU) | RoBERTa-base (125M, GPU) |
|---|---|---|---|
| Find the aspects (span F1) | 57.8 / 73.2 | 82.9 / 87.2 | **84.2 / 90.2** |
| Opinion on each given aspect (macro-F1) | 60.4 / 64.4 | 70.9 / 75.9 | **76.3 / 78.4** |
| Both at once, end to end (F1) | 40.8 / 57.2 | 61.8 / 69.3 | **65.5 / 74.2** |
| Implicit categories, restaurants (detection F1) | – | 88.9 | **92.1** |
| Prompted LLM, Qwen2.5-1.5B, no training, opinion (0-shot → 3-shot) | 61.8 / 62.6 → 76.5 / 70.4 | | |

**After tuning on dev** (RoBERTa-base, 30 runs, [`results/tuning_roberta-base.md`](results/tuning_roberta-base.md)):
extraction **87.1 / 90.8**, opinion 75.2 / **81.1**, end to end **68.6 / 76.6**. On laptop opinion the dev winner is
worse on test than the recipe (75.2 vs 76.3): with 225 dev aspects, settings one point apart cannot be ranked, and we
report the dev-selected number rather than the best test score (79.3).

What we learned, in seven lines:

1. **Fine-tuning is the decisive step.** Freezing the encoder costs 26 (ELECTRA) to 50 (RoBERTa) points.
2. **Knowing which aspect to judge matters exactly where ABSA is needed.** On average it is worth 1.3 points, but on
   the 105 laptop aspects in sentences that mix opinions it is worth **18.6** (RoBERTa, p < 0.001). SemEval simply has
   few such sentences.
3. **The best design depends on the model size.** With RoBERTa, averaging the aspect's own vectors beats the first
   token (+3.0); the joint model's span-pooled polarity head reaches **80.5** on laptops.
4. **One encoder can do both sub-tasks**, but the weight between them must be tuned per encoder.
5. **A bigger model fixes scope errors (negation, contrast: −23 to −31%), not neutral ones (+10%).** The main
   remaining failure is seeing an opinion where an aspect is only mentioned.
6. **A 1.5B LLM with three examples ties RoBERTa on laptop polarity only**, is 12× larger and cannot extract aspects.
7. **Two fixes we derived from the error analysis did not work, and we can say why** (CRF, negation templates).

## Start here (Saty)

A 30-minute tour that covers everything you need to present and answer questions.

1. **Read the report** ([`report.pdf`](report.pdf), 10 pages). It is the reference for every number.
2. **Run the demo**: `pip install -r requirements.txt`, then `streamlit run app.py`. Try the examples, the
   "Why this polarity?" panel and the "Analyse many reviews" tab.
3. **Open three files** to understand the code: [`models/advanced.py`](models/advanced.py) (the three models),
   [`src/training.py`](src/training.py) (one training loop for every task), [`src/evaluation.py`](src/evaluation.py)
   (metrics and the bootstrap). Every non-obvious line has a comment that says *why*.
4. **Read [Design choices](#design-choices)** below: one line per decision, with the alternative and the evidence.
5. **Read [Questions to expect](#questions-to-expect)** and the video script.

How the work is organised: every experiment is a YAML configuration plus command-line overrides, run by
[`scripts/run_experiments.py`](scripts/run_experiments.py) (CPU: ELECTRA-small) or the Colab notebook (GPU:
RoBERTa). Each run writes its config, metrics and test predictions to `results/runs/<encoder>/<run>/`, and every
table and figure is regenerated from those files by scripts, never typed by hand.

## The brief, point by point

What the brief asks for, what we did, and where to find it (full map: [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md)).

**ABSA goals (option 7)**

| Brief | What we did | Where |
|---|---|---|
| Extract aspect terms | BIO tagger on a fine-tuned encoder, optional CRF; two baselines | `models/advanced.py`, `models/crf.py`, `models/baseline.py` |
| Sentiment per aspect | (sentence, aspect) pair classifier; four baselines including a prompted LLM | `models/advanced.py`, `scripts/llm_baseline.py` |
| Implicit aspects | Category model: (sentence, category) → none / negative / neutral / positive | `acsa` task in `src/training.py` |
| Aggregate across reviews + dashboard | "Analyse many reviews" tab: counts and polarity per aspect, CSV export | `src/inference.py::aggregate`, `app.py` |
| Multiple aspects per sentence | Pair input vs aspect-blind ablation, analysed on mixed-opinion sentences | report § 4.3 |
| Negation and modifier scope | Negation error category; negation augmentation experiment | report § 4.3, § 5 |
| Joint / multi-task models | `JointABSA`: one encoder, two heads, λ-weighted loss | `models/advanced.py` |
| Metrics: extraction F1, aspect-sentiment F1, end to end | All three, with confidence intervals | `src/evaluation.py` |

**Grading criteria (100 points) and the evidence for each**

| Criterion | Points | Evidence |
|---|---|---|
| Implementation | 30 | Modular code, typed and documented; CRF written from scratch; one config-driven training loop; 28 unit tests; pinned dependencies; every number reproducible with one command |
| Experimentation | 20 | 5 baselines + LLM; 2 encoders; 10 ablations; 3 seeds; dev-set tuning; bootstrap CIs and paired tests |
| Error analysis | 15 | Every test error of both encoders categorised (616 polarity, 698 extraction); quantitative tables; qualitative examples; what scale fixes and what it does not |
| Technical report | 15 | All required sections, 17 references, 10 pages |
| Demo and presentation | 10 | Streamlit demo with explanations and dashboard; slides and script for the video |
| Documentation | 5 | This README, docstrings, comments explaining *why*, `docs/` |
| Docker and deployment | 5 | Dockerfile with a health check, built and started in CI on every push |

**Prohibited practices.** No model implementation is copied: the taggers, classifiers, joint model and CRF are written
here on top of `transformers` encoders, which the brief allows. No commercial API is used: the LLM baseline runs an
open model locally. Every paper and the dataset are cited.

## Installation

Python 3.10+ (tested on 3.12). A GPU is optional: everything runs on CPU with ELECTRA-small.

```bash
git clone https://github.com/Polluxgnr/nlp-absa-semeval2014.git
cd nlp-absa-semeval2014
pip install -r requirements.txt     # pinned versions used for every result
make data                           # download the SemEval XML and build the splits
make test                           # ruff + unit tests, offline
```

Without `make` (Windows): `python data/scripts/download.py`, `python -m src.preprocessing`, `ruff check .`, `pytest -q`.

## Dataset

**SemEval-2014 Task 4** ([Pontiki et al., 2014](https://aclanthology.org/S14-2004)): English laptop and restaurant
reviews, with each aspect term, its character offsets and its polarity; restaurant sentences also have aspect
categories. We parse the original XML ourselves (mirrored on the Hugging Face Hub as `alexcadillon/SemEval2014Task4`).

| Split | Sentences | With aspects | Aspect terms | Positive | Negative | Neutral | Conflict | Multi-word |
|---|---|---|---|---|---|---|---|---|
| Laptops train | 2,741 | 1,342 | 2,133 | 889 | 786 | 417 | 41 | 36.6% |
| Laptops dev | 304 | 146 | 225 | 98 | 80 | 43 | 4 | 38.7% |
| Laptops test | 800 | 422 | 654 | 341 | 128 | 169 | 16 | 44.3% |
| Restaurants train | 2,737 | 1,809 | 3,300 | 1,941 | 721 | 558 | 80 | 25.0% |
| Restaurants dev | 304 | 212 | 393 | 223 | 84 | 75 | 11 | 20.9% |
| Restaurants test | 800 | 606 | 1,134 | 728 | 196 | 196 | 14 | 28.0% |

Two facts shape everything else: positive opinions dominate (so accuracy is misleading), and 283 of the 654 laptop
test aspects never appear in training (so a word list cannot work).

Preprocessing ([`src/preprocessing.py`](src/preprocessing.py)): offsets checked against the text (all matched);
gold spans turned into BIO tags and aligned to sub-tokens through the tokenizer's character offsets; `conflict`
aspects kept for extraction, dropped from polarity (the usual setting); 10% of training sentences held out as dev.

## How the system works

```
review ──► encoder (ELECTRA-small / RoBERTa) ──► B-I-O tag per sub-token ──► aspect spans ─┐
                         │                                                                  ├─► (aspect, polarity) pairs
                         └──────────────► mean of the span's vectors ──► MLP ──► polarity ──┘
```

| Component | Idea in one sentence | Code |
|---|---|---|
| Lexicon tagger (baseline) | Tag every training aspect term found in the text, if it is usually an aspect | `models/baseline.py` |
| Feature tagger (baseline) | Logistic regression per token on the word, its shape and its neighbours | `models/baseline.py` |
| Majority, VADER, TF-IDF (baselines) | Most frequent class; sentiment lexicon around the aspect; bag of words + aspect window | `models/baseline.py` |
| Prompted LLM (baseline) | Qwen2.5-1.5B-Instruct answers one word, with 0 or 3 examples in the prompt | `scripts/llm_baseline.py` |
| BIO tagger | Encoder + one linear layer predicting Begin / Inside / Outside for each sub-token | `TokenTagger` |
| CRF layer (option) | Scores whole tag sequences so the output is always coherent; forward algorithm + Viterbi, written from scratch | `models/crf.py` |
| Pair classifier | The encoder reads "sentence ‖ aspect", so it knows which aspect to judge | `AspectClassifier` |
| Joint model | One encoder, two heads; loss = λ·tagging + (1−λ)·polarity; at test time the polarity head reads the predicted spans | `JointABSA` |
| Implicit aspects | The pair classifier with a category name instead of an aspect, plus a "none" class | `acsa` task |
| Negation augmentation (experiment) | "the screen is great" → "the screen is not great", labelled negative | `src/augmentation.py` |

## Design choices

Each decision, the alternative, and why. The evidence column points to an experiment when there is one.

**Data and evaluation**

| Decision | Alternative | Why |
|---|---|---|
| Both domains | One domain | Conclusions are tested twice, and we can measure domain transfer. |
| Parse the original XML | A pre-processed copy | Copies drop aspect-free sentences, which the tagger needs to learn *not* to extract. |
| Dev = 10% of train | Choose on test | Anything chosen on test inflates the score. Test is read once per run. |
| **Macro-F1** for polarity | Accuracy | "Always positive" gets 53–65% accuracy but only 23–26 macro-F1. |
| Exact-match span F1 | Partial match | The SemEval protocol; "battery" for "battery life" is wrong for a user. |
| Bootstrap over **sentences** | Over aspects | Aspects of one sentence share context; resampling them separately makes intervals too narrow. |
| Paired bootstrap | Compare CIs | Both systems scored on the same resampled sentences (Koehn, 2004). |
| 3 seeds | One run | Noise is ±0.4 (ELECTRA) to ±0.9 (RoBERTa); smaller gaps are not interpreted. |

**Models**

| Decision | Alternative | Why (evidence) |
|---|---|---|
| Fine-tune a pretrained encoder | Train from scratch, frozen features | 3,000 sentences cannot teach English; frozen encoder −26 / −50 points. |
| Two encoders: ELECTRA-small and RoBERTa-base | One | Shows what scale changes; ELECTRA keeps 93–98% of RoBERTa's score on a CPU. |
| BIO tagging with offset alignment | Span enumeration | Simple, handles multi-word terms, labels exact at character level. |
| (sentence, aspect) pair input | Sentence only | +18.6 points on mixed-opinion sentences (RoBERTa). |
| First-token pooling as the main setting | Span pooling | Equal with ELECTRA; span pooling wins with RoBERTa (+3.0). Kept as an ablation so both are reported. |
| Joint model with teacher forcing | Pipeline of two models | One pass for the whole task; gold spans in training because early predicted spans are mostly wrong. |
| λ tuned per encoder | Fixed λ | 0.8 helps ELECTRA (+5.1 E2E) and hurts RoBERTa (−1.5). |
| No class weights | Weighted loss | −3.7 with ELECTRA, neutral with RoBERTa. |
| Negation augmentation positive → negative only | Flip both ways | "not great" is negative; "not bad" is not reliably positive. |
| Open LLM run locally | Commercial API | The brief forbids relying on API calls; also reproducible. |

**Training**

| Decision | Why |
|---|---|
| AdamW, weight decay 0.01, 10% warm-up then linear decay | Standard fine-tuning recipe; warm-up protects pretrained weights from the random head's first gradients. |
| Encoder LR 1e-4 (ELECTRA) / 2e-5 (RoBERTa), heads 10× higher | Each model's published recipe; new heads start random and need bigger steps. |
| 5 epochs, best dev epoch kept | Dev curves flatten after 3–4 epochs; the joint model is the exception (tuned up to 8). |
| Clipping 1.0, dropout 0.1, batch 16, max length 128 | Common defaults; the longest sentence has 91 sub-tokens, nothing is cut. |
| YAML config + command-line overrides, fixed seeds | Any number is reproduced by one command; an ablation differs from the main run by one key. |

## Training and tuning

```bash
make baselines                                            # all baselines, both domains
python -m src.training --config configs/config.yaml       # one run (default: polarity, laptops)
python -m src.training --set task=joint domain=restaurants tag_loss_weight=0.8
python -m src.training --set task=ate use_crf=true        # tagger with CRF
make experiments                                          # whole suite on CPU (ELECTRA-small)
python -m scripts.llm_baseline --domain laptops --shots 3 # prompted LLM baseline (GPU recommended)
python -m scripts.tune --profile colab                    # dev-set tuning grid (GPU)
python -m scripts.run_experiments --profile large         # RoBERTa-large main runs (ready, not run: needs an A100)
```

**On a GPU (Google Colab).** Make an archive with
`git archive --format=zip -o absa-semeval2014.zip --prefix=absa-semeval2014/ HEAD`, open
[`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb), choose a GPU runtime, upload the archive and *Run all*.
It runs the LLM baselines, the RoBERTa-base suite and the tuning grid, then downloads one zip with every
result; unzip it at the project root. On an A100 the whole thing takes about an hour.

**Tuning.** [`scripts/tune.py`](scripts/tune.py) trains a small grid per task (learning rate and pooling for
polarity, learning rate for extraction, λ and number of epochs for the joint model) and picks the best point on the
**dev** set only. The test score of the selected point is the one we report; the others are listed for transparency
in `results/tuning_roberta-base.md`. The grids are small on purpose: with test sets this size, a wide search mostly
fits noise.

## Evaluation

Extraction: exact-match span precision, recall, F1. Polarity: accuracy and macro-F1 on the gold aspects. End to end:
a prediction counts only if span **and** polarity are right. Every score has a 95% bootstrap interval (1,000
resamples of test sentences), and every comparison a paired bootstrap p-value.

```bash
make tables     # results/tables.md (ELECTRA-small); add --tag roberta-base for the GPU tables
make errors     # error analysis of the main runs
make report     # figures + report.pdf + report/slides.pdf from results/
```

## Ablations

Laptop polarity, macro-F1, one configuration key changed at a time (Δ vs the main model, p one-sided).

| Variant | ELECTRA-small | RoBERTa-base |
|---|---|---|
| Main: pair input, first-token pooling | 70.9 | 76.3 |
| Frozen encoder | 45.3 (−25.7, p < .001) | 26.2 (−50.1, p < .001) |
| Aspect not given | 69.7 (−1.3) | 75.0 (−1.3) |
| … on the 105 mixed-opinion aspects | −5.6 (p = .14) | **−18.6 (p < .001)** |
| Aspect marked inline instead of a pair | 67.8 (−3.2, p = .04) | 78.1 (+1.8) |
| Span pooling | 69.8 (−1.1) | **79.3 (+3.0)** |
| Class weights | 67.2 (−3.7, p = .04) | 77.0 (+0.7) |
| Trained on restaurants only | 70.8 (−0.2) | 75.3 (−1.0) |
| Trained on both domains | 72.1 (+1.1) | 75.5 (−0.8) |
| Negation augmentation | 68.1 (−2.8) | 76.5 (+0.2) |
| 3 seeds | 71.3 ± 0.4 | 77.3 ± 0.9 |

Joint model: λ = 0.8 instead of 0.5 gives 61.8 vs 56.7 end-to-end F1 with ELECTRA, 64.0 vs 65.5 with RoBERTa.
CRF tagger: −0.1 to +1.2 extraction F1 across encoders and domains, never significant.

## Error analysis

[`scripts/error_analysis.py`](scripts/error_analysis.py) puts **every** test error in a category with fixed rules
(negation near the aspect, contrast word, comparative, several opinions in the sentence, neutral involved, no
sentiment word nearby, unseen aspect) and writes one CSV per run that we then read by hand
([`results/error_analysis/`](results/error_analysis/)).

| Polarity errors, both domains | ELECTRA-small (335) | RoBERTa-base (281) | Change |
|---|---|---|---|
| Neutral involved | 100 | 110 | +10% |
| Several opinions in the sentence | 74 | 57 | −23% |
| Negation near the aspect | 61 | 47 | −23% |
| Contrast ("but", "however") | 48 | 33 | −31% |
| Comparative ("than", "beats") | 20 | 16 | −20% |
| No sentiment word nearby | 20 | 11 | −45% |

**What a bigger model fixes.** RoBERTa gets *"Did not enjoy the new Windows 8"*, *"They don't just look good"* and
*"only 2 USB ports"* right; ELECTRA-small does not. These are scope problems: which words modify which aspect.

**What it does not fix.** Neutral errors go *up*. *"I wanted a computer that had great performance"* is read as a
positive review of the performance, but it is a wish. Some gold labels are debatable (*"nor is there an SD card
slot"* is annotated neutral). Comparisons still fail: in *"this operating system beats Windows easily"* both models
call Windows positive. In extraction, about 45% of errors are boundaries ("battery" for "battery life"), whatever
the model, and several "false positives" are real aspects the annotators skipped ("charging", "presses").

**What we tried because of it, and what happened.** A CRF layer for boundaries: no significant change, because the
tagger never produced invalid sequences in the first place. Negation templates: the small model learned "not =
negative" and lost 3–5 points; RoBERTa ignored them. Both are reported as negative results in the report (§ 4.3).

## Demo

```bash
streamlit run app.py
```

One review: aspects highlighted by polarity, confidence per class, word importance by occlusion ("Why this
polarity?"), implicit categories for restaurants, inference time and model size. Many reviews (paste or upload
.txt / .csv): a dashboard of the most discussed aspects and their polarity, with CSV export. Empty, too long or
malformed input gets a clear message. The demo uses the ELECTRA-small joint model (165 ms per review on a laptop CPU);
without trained weights it falls back to the baselines.

## Docker

```bash
docker build -t nlp-project .
docker run -p 8501:8501 nlp-project      # then open http://localhost:8501
```

CPU PyTorch, data built at image creation, health check on `/_stcore/health`. GitHub Actions builds the image and
checks the health endpoint on every push. Trained `model.pt` files present in `results/runs/` are copied into the
image (they are not in git; train them with `make experiments` or copy them in).

## Engineering practices

* **Reproducibility**: pinned `requirements.txt`; fixed seeds; each run saves its config next to its metrics and
  predictions; dev/test separation; tables, figures and both PDFs regenerated from `results/` by scripts.
* **Quality gates**: `ruff`, 28 unit tests (preprocessing, metrics against scikit-learn, CRF against brute force,
  forward passes, augmentation rules, LLM answer parsing, config parsing), Docker build, all in CI; `pre-commit` locally.
* **Code**: type hints and docstrings, comments that explain *why*, small modules with one job, configuration
  instead of code edits, one CLI per script, failures in a long run logged and skipped rather than fatal.
* **Honesty in results**: confidence intervals everywhere, paired tests, seed variance, negative results reported.

## Project structure

```
nlp-absa-semeval2014/
├── data/
│   ├── raw/                  original SemEval-2014 XML
│   ├── processed/            train/dev/test as JSON lines + stats.json
│   └── scripts/download.py
├── models/
│   ├── baseline.py           lexicon & feature taggers, majority, VADER, TF-IDF classifiers
│   ├── advanced.py           TokenTagger (+CRF), AspectClassifier, JointABSA, input encoding
│   ├── crf.py                linear-chain CRF: forward algorithm and Viterbi, from scratch
│   └── utils.py              seeding, tokenisation with offsets, BIO <-> spans, JSON lines
├── src/
│   ├── preprocessing.py      XML parsing, offset checks, dev split, statistics
│   ├── augmentation.py       negation augmentation rule
│   ├── training.py           config-driven fine-tuning for every task
│   ├── evaluation.py         metrics, sentence-level bootstrap, paired tests
│   └── inference.py          ABSAPipeline used by the demo, occlusion, aggregation
├── scripts/
│   ├── run_baselines.py      all baselines
│   ├── run_experiments.py    the experiment suite (profiles: local, colab, large)
│   ├── tune.py               dev-set hyperparameter grid
│   ├── llm_baseline.py       prompted LLM (Hugging Face or any OpenAI-compatible endpoint)
│   ├── make_tables.py        results/tables*.md with CIs and p-values
│   └── error_analysis.py     error categories, CSV per run
├── notebooks/                exploration, analysis, colab_train (GPU runs)
├── configs/config.yaml       default hyperparameters (any key overridable)
├── report/                   report.html, slides.html, figures, build script, video script
├── docs/                     ASSIGNMENT.md (the brief), REQUIREMENTS.md (requirement → file)
├── results/                  runs (config, metrics, predictions), tables, error analysis
├── tests/test_model.py       unit tests
├── .github/workflows/        CI: lint, tests, Docker build + health check
├── app.py                    Streamlit demo
├── report.pdf                the technical report
└── Dockerfile · Makefile · pyproject.toml · requirements.txt · .pre-commit-config.yaml
```

## What we did not do, and what could come next

| Idea | Why it would help | Effort |
|---|---|---|
| Opinion-term extraction (aspect, opinion, polarity triplets) | Separates "mentioned" from "evaluated", our largest error | medium (needs ASTE labels) |
| Evaluate on MAMS | Every sentence has several opinions: tests the aspect effect properly | small |
| Larger or review-adapted encoders (DeBERTa-v3, post-training on reviews) | Usually +2–4 points on SemEval | GPU time |
| Calibrate the demo's confidence (temperature scaling) | Confidence bars that mean what they say | small |
| SemEval-2015/2016, other languages | Generalisation; 2016 has 8 languages | medium |
| The joint model in the demo with RoBERTa | Better demo predictions, at 500 MB and slower CPU inference | small |

## Video

The brief asks for a 10–15 minute video, sent to the teacher by email. Everything except the voice is generated:

```bash
make video        # or: python -m scripts.make_video_assets && python -m scripts.video_plan && python -m scripts.rough_cut
```

| Output | What it is |
|---|---|
| [`report/video_plan.yaml`](report/video_plan.yaml) | **The source**: 17 shots, who speaks, how long, what is on screen, and the French voice-over text |
| [`report/VIDEO_SCRIPT.md`](report/VIDEO_SCRIPT.md) | The script to rehearse, generated from the plan, with likely questions and answers |
| `video/index.html` | The editing page: every shot in order with its images, clips and text, plus the CapCut steps |
| `video/shots/NN_*.mp4` | One silent MP4 per shot, already at its target length |
| `video/rough_cut.mp4` | All shots joined (about 12.5 minutes): record the voice-over on top of it |
| `video/slides`, `code`, `figures`, `report`, `demo` | The sources: slides at 1080p, annotated code cards, report figures and pages, and five demo clips recorded with Playwright |

The demo clips are recorded by a script (`scripts/make_video_assets.py`) that drives the real app: it types at human
speed and trims the loading time, so they can be re-recorded identically whenever the model changes. `video/` is
generated and not committed.

To finish the video: open `video/index.html`, import `video/shots/` into CapCut (or Canva) in order, record the
voice-over shot by shot (Pollux and Saty alternate), adjust each shot to its voice, export in 1080p.

## Questions to expect

| Question | Short answer |
|---|---|
| Why macro-F1? | Classes are imbalanced; accuracy rewards always saying "positive". |
| Why resample sentences in the bootstrap? | Aspects of one sentence are not independent. |
| Why does the aspect-blind model do almost as well? | Most sentences carry one opinion. On mixed sentences the gap is 18.6 points. |
| Why does RoBERTa not fix neutral errors? | Whether a mention is an evaluation depends on intent and annotation conventions, not on understanding the words. |
| Why did the CRF not help? | The softmax tagger already produced valid sequences; boundary errors are about term extent. |
| Why not just use the LLM? | It ties only on laptops, is 12× bigger, needs a GPU and cannot extract aspects. |
| Did you tune on the test set? | No: tuning and early stopping use dev only; test is read once per run. |
| What would you do next? | Opinion-term extraction, MAMS, calibration (see above). |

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
**Données** : SemEval-2014, avis sur des ordinateurs et des restaurants. **Méthode** : baselines simples, un LLM
sans entraînement, puis des transformers fine-tunés (étiqueteur B-I-O, classifieur (phrase, aspect), modèle joint
à un seul encodeur), avec deux tailles d'encodeur. **Résultats** : avec RoBERTa-base, 84,2 / 90,2 de F1 pour trouver
les aspects, 76,3 / 78,4 de macro-F1 pour l'opinion et 65,5 / 74,2 de F1 pour la tâche complète, soit +14 à +27
points sur les baselines (p < 0,001). **Ce qu'on a appris** : le fine-tuning est l'élément clé ; donner l'aspect au
modèle compte énormément dans les phrases à plusieurs opinions (+18,6 points) ; un modèle plus gros corrige les
erreurs de portée (négation, contraste) mais pas celles du neutre ; le CRF et les négations générées n'aident pas, et
on explique pourquoi. Le rapport est dans `report.pdf`, les diapositives dans `report/slides.pdf`, le script de la
vidéo dans `report/VIDEO_SCRIPT.md`.
