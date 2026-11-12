# Report outline (5–10 pages + references)

The teacher grades the report on clarity, completeness and methodology, and his rules ask that the
written work be your own. Use this outline as your plan: every number, table and figure it points to is
already produced by the code, but write the text in your own words. You will defend it in the video.

Numbers: `results/tables.md`, `results/summary.json`, `results/error_analysis/*/summary.md`,
`data/processed/stats.json`. Figures: `notebooks/exploration.ipynb`, `notebooks/analysis.ipynb`.

---

## Abstract (150–200 words)
Problem (aspect-level opinions, not overall sentiment) → data (SemEval-2014 laptops + restaurants) →
what you compared (baselines vs transformer pair classifier vs joint multi-task model; implicit categories)
→ headline numbers (best ATSC macro-F1 and E2E F1 per domain, gain over TF-IDF with p-value) → main error
finding (neutral boundary and negation/contrast dominate) → demo.

## 1. Introduction (~0.75 page)
* Motivation: product teams need per-feature feedback; mixed reviews average out.
* Problem statement: given a review sentence, return (aspect span, polarity) pairs + implicit categories.
* Research questions (answer each one explicitly in the conclusion):
  1. How much do pretrained transformers improve over feature-based baselines on each sub-task?
  2. Does telling the model *which* aspect to judge matter, and how should it be encoded (pair vs inline marker vs span pooling)?
  3. Does sharing one encoder for extraction and polarity (joint model) beat a pipeline?
  4. Which linguistic phenomena cause the remaining errors?
* Contributions: bullet list (system, ablations, error taxonomy over 100+ errors, demo).

## 2. Related work (≥ 10 papers, ~1 page)
Group them; one or two sentences each on what they did and how your work relates.
* Task & data: Pontiki et al. 2014 (SemEval-2014 Task 4).
* Lexicon / feature methods: Hutto & Gilbert 2014 (VADER); feature-based/CRF systems of SemEval-2014.
* Neural aspect-level models: Tang et al. 2016 (TD-LSTM), Wang et al. 2016 (ATAE-LSTM), Zhang et al. 2019 (ASGCN).
* Pretrained transformers: Devlin et al. 2019 (BERT), Liu et al. 2019 (RoBERTa), Clark et al. 2020 (ELECTRA).
* BERT for ABSA: Sun et al. 2019 (auxiliary sentence = your pair input), Xu et al. 2019 (post-training),
  Li et al. 2019 (end-to-end BERT tagging = your joint model's motivation).
* Evaluation: Koehn 2004 (bootstrap significance). Explanations: Zeiler & Fergus 2014 (occlusion).

## 3. Methodology (~1.5 pages)
3.1 Data: table from README (splits, class distribution), preprocessing choices (offset repair, BIO via
offsets, conflict dropped from polarity, dev split). Figure: polarity distribution (exploration notebook).
3.2 Baselines: one paragraph each (lexicon tagger with precision filter; feature LR tagger; majority; VADER window;
TF-IDF sentence + window LR).
3.3 Transformer models: figure of the joint architecture (encoder → BIO head; span mean → MLP → polarity);
equations: span pooling (mean of hidden states under the span mask), loss L = λ·CE_tag + (1−λ)·CE_pol.
Input modes for ATSC. Category model for implicit aspects.
3.4 Training: optimiser, schedule, LRs, epochs, early stopping on dev, seeds; hardware (CPU for ELECTRA-small,
Colab T4 for RoBERTa-base); training times from metrics.json (`train_seconds`).
3.5 Implementation: code structure, tests, reproducibility (seeds, configs, Docker).

## 4. Experiments (~1.5 pages)
4.1 Setup and metrics (macro-F1 because of class imbalance; exact-match span F1; E2E F1; bootstrap CIs).
4.2 Baseline comparison: tables "Aspect polarity", "Aspect term extraction", "End-to-end" from results/tables.md,
with the paired bootstrap p-values.
4.3 Ablations (need ≥ 3; you have 7 + λ): sentence-only (is the aspect needed?), marker vs pair, span vs CLS pooling,
frozen encoder (does fine-tuning matter?), class weights, cross-domain and two-domain training, joint λ.
For each: one sentence of result + one sentence of interpretation.
4.4 Hyperparameters: dev curves per epoch (analysis notebook), LR choice, seed variance (mean ± std).
4.5 Statistical significance: say which differences are significant at 0.05 and which are not.

## 5. Error analysis (≥ 2 pages; 15 points)
* Quantitative: table of primary categories with counts and shares (results/error_analysis/.../summary.md),
  for both domains; tag co-occurrence counts; confusion matrix figure; ATE error types (false positive /
  false negative / boundary) with multi-word and unseen shares.
* Qualitative: 2–3 examples per main category from summary.md / atsc_errors.csv (fill `manual_note`
  for the ones you discuss: *why* did the model fail?).
* Failure modes to discuss: neutral boundary (annotation ambiguity), negation scope, contrast ("but") shifting
  sentiment between aspects, comparatives, implicit sentiment without opinion words, boundary errors on
  multi-word terms, unseen aspects.
* Baseline vs transformer: which categories the transformer fixes (compare the TF-IDF error file with the
  transformer's) and which remain.
* Insights → concrete improvements (feeds Future Work).

## 6. Discussion (~0.5 page)
Insights, limitations (English only, 2014 data, small dev set, CPU-limited model size), ethics
(fake-review manipulation, bias toward product language, using reviews without consent, over-trusting confidence).

## 7. Conclusion and future work (~0.25 page)
Answer the four research questions in order; future work from the README.

## Video (10–15 min) suggested plan
1 min problem · 2 min data + approach · 3 min results and ablations · 3 min error analysis · 3 min live demo
(single review, explanation, batch dashboard) · 1 min limits and future work.
