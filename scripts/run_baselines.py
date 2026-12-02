"""Train and evaluate every baseline on both domains, with bootstrap 95% CIs.

Outputs
  results/baselines.json                       metrics per system and domain
  results/predictions/<system>_<domain>.jsonl  test predictions for error analysis

Run:  python -m scripts.run_baselines
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from models.baseline import (
    FeatureTagger,
    LexiconTagger,
    MajorityClassifier,
    TfidfAspectClassifier,
    VaderWindowClassifier,
)
from models.utils import set_seed, write_jsonl
from src.evaluation import ate_metrics, atsc_metrics, bootstrap_ci, e2e_metrics, macro_f1_stat, n_units, span_f1_stat
from src.preprocessing import ate_data, atsc_data, e2e_gold, load_split

OUT = Path("results")
DOMAINS = ["laptops", "restaurants"]


def run(seed: int = 42) -> dict:
    """Train and evaluate every baseline on both domains."""
    set_seed(seed)
    results: dict = {}
    for domain in DOMAINS:
        train = load_split(domain, "train") + load_split(domain, "dev")  # baselines need no dev
        test = load_split(domain, "test")
        res = results.setdefault(domain, {})

        # ---- ATE
        tr_texts, tr_spans = ate_data(train)
        te_texts, te_spans = ate_data(test)
        taggers = {"lexicon": LexiconTagger(), "feature_lr": FeatureTagger()}
        ate_preds = {}
        for name, tagger in taggers.items():
            t0 = time.perf_counter()
            tagger.fit(tr_texts, tr_spans)
            pred = tagger.predict(te_texts)
            ate_preds[name] = pred
            m = ate_metrics(te_spans, pred)
            m["f1_ci"] = bootstrap_ci(span_f1_stat(te_spans, pred), len(te_texts))
            m["seconds"] = round(time.perf_counter() - t0, 2)
            res[f"ate/{name}"] = m
            write_jsonl([{"id": r["id"], "text": r["text"], "gold": g, "pred": p}
                         for r, g, p in zip(test, te_spans, pred)], OUT / "predictions" / f"ate_{name}_{domain}.jsonl")

        # ---- ATSC on gold aspects
        Xtr, ytr, _ = atsc_data(train)
        Xte, yte, meta = atsc_data(test)
        classifiers = {"majority": MajorityClassifier(), "vader": VaderWindowClassifier(),
                       "tfidf_lr": TfidfAspectClassifier()}
        for name, clf in classifiers.items():
            t0 = time.perf_counter()
            pred = clf.fit(Xtr, ytr).predict(Xte)
            m = atsc_metrics(yte, pred)
            ids = [mt["id"] for mt in meta]  # resample sentences, not aspects
            m["macro_f1_ci"] = bootstrap_ci(macro_f1_stat(yte, pred, ids), n_units(ids))
            m["seconds"] = round(time.perf_counter() - t0, 2)
            res[f"atsc/{name}"] = m
            write_jsonl([{**mt, "text": x[0], "span": x[1], "gold": g, "pred": p}
                         for mt, x, g, p in zip(meta, Xte, yte, pred)], OUT / "predictions" / f"atsc_{name}_{domain}.jsonl")

        # ---- E2E pipeline: feature tagger -> TF-IDF polarity
        tfidf = classifiers["tfidf_lr"]
        pipe_pred = []
        for text, spans in zip(te_texts, ate_preds["feature_lr"]):
            pols = tfidf.predict([(text, s) for s in spans]) if spans else []
            pipe_pred.append([(s[0], s[1], p) for s, p in zip(spans, pols)])
        gold = e2e_gold(test)
        m = e2e_metrics(gold, pipe_pred)
        m["f1_ci"] = bootstrap_ci(span_f1_stat(gold, pipe_pred), len(gold))
        res["e2e/feature_lr+tfidf_lr"] = m
    OUT.mkdir(exist_ok=True)
    (OUT / "baselines.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    for domain, res in run().items():
        print(f"\n== {domain}")
        for k, v in res.items():
            print(f"{k:28s}", {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})
