# Video script (target 13 minutes, limit 10–15)

Format: screen recording with your voice (OBS Studio or the Windows Game Bar, `Win + Alt + R`).
Each part says **what to show** and **what to say**. The "say" lines are talking points in spoken
English: read them once, then say them in your own words; the teacher asks questions afterwards, so
you must be able to explain every sentence.

Numbers marked `[tables.md]` come from `results/tables.md` once all experiments have finished
(`python -m scripts.make_tables`). Fill them in before recording.

**Before recording**
- Open these tabs: the GitHub repo, `README.md`, `results/tables.md`, `results/error_analysis/.../summary.md`,
  `notebooks/exploration.ipynb`, `notebooks/analysis.ipynb`, VS Code on `models/advanced.py`.
- Start the demo: `streamlit run app.py`, select **laptops** + **transformer** once so the model is loaded.
- Close notifications; zoom the browser to 125% so text is readable in the video.

---

## 1. The problem · 0:00–1:15

**Show:** the demo's first page, with this review typed but not analysed yet:
*"The battery life is amazing but the screen is too dim and support never answered."*

**Say:**
- "Is this review positive or negative? Both. The customer loves the battery, dislikes the screen and
  is angry at support. A single sentiment score for the whole review hides exactly what a product team needs."
- "That's aspect-based sentiment analysis: find the aspects a review talks about, and the opinion on each one."
- "I worked on the SemEval-2014 Task 4 benchmark, laptop and restaurant reviews, and built a full system:
  extraction, polarity, an end-to-end model, error analysis and this demo."

## 2. Task and data · 1:15–2:45

**Show:** README "Dataset" table, then the polarity-distribution chart in `exploration.ipynb`.

**Say:**
- "The task has three sub-problems: aspect term extraction, finding the spans; aspect polarity, classifying
  each one as positive, negative or neutral; and end-to-end, doing both at once."
- "About 3,000 training sentences per domain. Two things make it hard: the classes are imbalanced, positive
  dominates and neutral is rare, so I use macro-F1 as the main metric, not accuracy. And many aspects are
  multi-word, like 'battery life': 44% in the laptop test set."
- "Sentences can contain aspects with different opinions: 154 laptop training sentences mix polarities.
  That's why the model must be told which aspect it is judging."
- "Preprocessing: I check the character offsets against the text, keep a 10% dev split for model selection,
  and convert spans to BIO tags aligned with the tokenizer's sub-words."

## 3. Approach · 2:45–5:00

**Show:** README "Model Architecture" table, then `models/advanced.py` scrolled to `JointABSA`.
If you made a diagram for the report, show it here.

**Say:**
- "I started simple, as the guidelines ask. Two extraction baselines: a lexicon of training aspect terms,
  and a logistic-regression tagger on word features. Three polarity baselines: majority class, VADER on the
  words around the aspect, and TF-IDF with logistic regression."
- "Then transformers. For extraction, a token classifier with B-I-O labels. For polarity, a sentence-pair
  model: the sentence goes in the first segment and the aspect in the second, so the same sentence gives
  different answers for 'battery' and for 'screen'."
- "My main model is a joint multi-task model: one shared encoder, two heads. The first tags the aspect spans;
  the second averages the hidden states of the span and predicts its polarity. The loss is a weighted sum of
  both. One forward pass does the whole task, and the two tasks can help each other."
- "For implicit aspects, like 'we waited an hour', which criticises the service without naming it, a
  category model predicts food, service, price, ambience on restaurants."
- "On CPU I used ELECTRA-small, 14 million parameters; on a Colab GPU, RoBERTa-base."

## 4. Results · 5:00–7:15

**Show:** `results/tables.md`, scrolling table by table.

**Say:**
- "Polarity on laptops: the best baseline, TF-IDF, reaches 60.4 macro-F1. The transformer reaches 70.9,
  with a 95% confidence interval from 67.1 to 74.5. The paired bootstrap test gives p `[tables.md]`, so the
  gain is significant." (Then the same sentence for restaurants: `[tables.md]`.)
- "Extraction: the feature-based tagger gets 57.8 F1 on laptops; the transformer gets `[tables.md]`.
  Most of the gain is recall: it finds terms it never saw in training."
- "End-to-end, where both the span and the polarity must be right: the pipeline baseline gets 40.8 on laptops,
  the joint model `[tables.md]`."
- "Over three seeds the main model gives `[tables.md]` plus or minus `[tables.md]`, so differences smaller
  than that are noise. That's why I report confidence intervals everywhere."

## 5. Ablations · 7:15–8:45

**Show:** the ablation table in `results/tables.md`.

**Say** (one line per row, then the lesson):
- "Removing the aspect from the input, so the model only sees the sentence: macro-F1 drops by `[tables.md]`.
  Telling the model which aspect to judge is essential, mostly on mixed sentences."
- "Marking the aspect inline instead of a second segment: `[tables.md]`. Span pooling instead of CLS: `[tables.md]`."
- "Freezing the encoder and training only the head: `[tables.md]`. Fine-tuning the encoder is where the gain is."
- "Training on restaurants and testing on laptops: `[tables.md]`. Domain shift matters, aspect vocabularies differ."
- "And for the joint model, putting more weight on tagging: `[tables.md]`."
- Lesson (say it in one sentence, in your words): which design choices matter most.

## 6. Error analysis · 8:45–10:45

**Show:** `results/error_analysis/.../summary.md` (category table), then the confusion matrix and the
error bar chart in `analysis.ipynb`, then 2–3 rows of `atsc_errors.csv`.

**Say:**
- "I categorised every test error, `[n]` polarity errors on laptops, more than the 100 required, with rules
  for negation, contrast, comparatives, mixed polarity, neutral boundary, implicit opinion and unseen aspects."
- "The biggest category is the neutral boundary: `[share]` of errors. Looking at examples, many 'neutral'
  aspects are just mentioned, like 'it came with Windows 8', and the model reads an opinion that isn't there;
  some gold labels are debatable too."
- "Second, negation and contrast: 'not the cheapest machine, but…'. The word 'but' flips the sentiment from
  one aspect to the next, and the model sometimes attaches the opinion to the wrong aspect."
- Read one example aloud: the sentence, the aspect, gold vs predicted, and *why* you think it failed.
- "Compared with the TF-IDF baseline, the transformer fixes most `[category]` errors but `[category]`
  stays hard. For extraction, the main errors are boundaries on multi-word terms."
- "These findings give my future work: negation-aware augmentation and a CRF or span layer for boundaries."

## 7. Live demo · 10:45–13:00

**Show and do**, in this order:
1. Laptops, the battery/screen example → **Analyse**. "Each aspect is coloured by polarity with its confidence.
   Inference takes `[ms]`, and the sidebar shows the model size."
2. "Why this polarity?" on *screen*. "Occlusion: I remove each word and measure the drop in probability.
   'dim' pushes negative, which is what we want: the explanation shows what the model actually used."
3. Example *"It came with Windows 8 installed and a 500GB hard drive."* → neutral aspects (or show a mistake
   honestly and connect it to the error analysis).
4. Switch to **restaurants**: *"The food was delicious but the waiter was rude and we waited an hour."* →
   explicit aspects plus implicit categories (service).
5. **Analyse many reviews** tab → paste the examples → dashboard of the most discussed aspects, CSV export.
   "This is what a product team would use."
6. Error handling: click Analyse with an empty box, then type "1234". "Invalid inputs get a clear message."
7. Optional, 15 seconds: terminal with `docker run -p 8501:8501 nlp-project` and `pytest -q` passing.

## 8. Limits and conclusion · 13:00–14:00

**Show:** README "Future Work", then the GitHub repo page.

**Say:**
- "Limits: English only, reviews from 2014, two domains; the CPU forced a small model locally; sarcasm and
  comparisons remain hard."
- "Ethics: aspect-level analysis can be used to game reviews or target competitors, and confidence scores
  aren't calibrated, so they shouldn't drive decisions alone."
- "To sum up: transformers improve every sub-task significantly over strong baselines, telling the model which
  aspect to judge is essential, and the remaining errors are concentrated in neutral, negation and contrast."
- "Everything is reproducible from the repository: one command per step, configs, tests and Docker. Thank you."

---

## Questions the teacher may ask (prepare one or two sentences each)

- Why macro-F1 instead of accuracy? Why drop `conflict`?
- What exactly does the paired bootstrap test, and why on sentences for span F1?
- How are sub-word predictions mapped back to word spans? (`decode_tags`)
- What is the difference between the pair input and the span pooling?
- Why does the joint model use gold spans during training (teacher forcing) and predicted spans at test time?
- Is occlusion faithful? What are its limits (cost, correlated words)?
- What would you change with a GPU and one more month?
