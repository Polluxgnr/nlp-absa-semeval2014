"""Categorise test-set errors of a system and write quantitative + qualitative summaries.

Polarity (ATSC) errors get one *primary* category (first matching rule, in priority
order) and every matching category as *tags*, so both "share of errors" and
"co-occurrence" can be reported:

  negation        a negator (not, no, n't, never, without...) near the aspect
  contrast        a contrast marker (but, however, although...) in the sentence
  comparative     a comparison (than, better, worse, compared...)
  mixed_polarity  the sentence holds other aspects with a different gold polarity
  neutral_border  gold or prediction is neutral (the hardest class boundary)
  implicit        no sentiment word near the aspect (VADER lexicon): opinion is implied
  unseen_aspect   the aspect term never appears as an aspect in training
  long_sentence   more than 30 tokens
  other           none of the above

Extraction (ATE) errors: false positive, false negative, boundary (overlapping but not exact),
plus tags multiword / unseen.

Outputs (results/error_analysis/<system>/):
  atsc_errors.csv, ate_errors.csv   one row per error, with categories, for manual review
  summary.json, summary.md          counts, shares and 3 examples per category

Run:  python -m scripts.error_analysis --run results/runs/electra-small/atsc_laptops_pair
      python -m scripts.error_analysis --run results/runs/electra-small/joint_laptops --ate
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from models.utils import context_window, read_jsonl, tokenize_with_offsets
from src.preprocessing import load_split

NEGATORS = re.compile(r"\b(not|no|never|nothing|none|nobody|without|hardly|barely|n't|cannot|cant|dont|isnt|wasnt|doesnt|didnt)\b|n't\b", re.I)
CONTRAST = re.compile(r"\b(but|however|although|though|yet|except|whereas|while|despite)\b", re.I)
COMPARATIVE = re.compile(r"\b(than|better|worse|compared|comparison|superior|inferior|more|less|prefer)\b", re.I)
ORDER = ["negation", "contrast", "comparative", "mixed_polarity", "neutral_border", "implicit",
         "unseen_aspect", "long_sentence"]


def _vader_lexicon() -> set[str]:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    return set(SentimentIntensityAnalyzer().lexicon)


def train_terms(domain: str) -> set[str]:
    """Lower-cased aspect terms seen in training (to flag unseen aspects)."""
    return {a["term"].lower() for r in load_split(domain, "train") for a in r["aspects"]}


def categorise_atsc(rows: list[dict], domain: str) -> pd.DataFrame:
    """One row per polarity error with primary category and all tags."""
    lex, seen = _vader_lexicon(), train_terms(domain)
    test = {r["id"]: r for r in load_split(domain, "test")}
    out = []
    for r in rows:
        if r["gold"] == r["pred"]:
            continue
        text, span = r["text"], tuple(r["span"])
        sent = test.get(r["id"], {"aspects": []})
        window = context_window(text, span, 6)
        tags = []
        if NEGATORS.search(window):
            tags.append("negation")
        if CONTRAST.search(text):
            tags.append("contrast")
        if COMPARATIVE.search(text):
            tags.append("comparative")
        others = {a["polarity"] for a in sent["aspects"] if (a["from"], a["to"]) != span and a["polarity"] != "conflict"}
        if others and others != {r["gold"]}:
            tags.append("mixed_polarity")
        if "neutral" in (r["gold"], r["pred"]):
            tags.append("neutral_border")
        if not any(w.lower() in lex for w, _, _ in tokenize_with_offsets(window)):
            tags.append("implicit")
        if text[span[0]:span[1]].lower() not in seen:
            tags.append("unseen_aspect")
        if len(tokenize_with_offsets(text)) > 30:
            tags.append("long_sentence")
        primary = next((c for c in ORDER if c in tags), "other")
        out.append({"id": r["id"], "aspect": text[span[0]:span[1]], "gold": r["gold"], "pred": r["pred"],
                    "confidence": max(r.get("probs") or [0]), "primary": primary, "tags": "|".join(tags) or "other",
                    "text": text, "manual_note": ""})
    return pd.DataFrame(out)


def categorise_ate(rows: list[dict], domain: str) -> pd.DataFrame:
    """One row per extraction error: false positive, false negative or boundary."""
    seen = train_terms(domain)
    out = []
    for r in rows:
        gold, pred = {tuple(x) for x in r["gold"]}, {tuple(x) for x in r["pred"]}
        text = r["text"]
        errors = []  # this sentence's errors only, tagged below
        for s, e in sorted(pred - gold):
            # A wrong prediction overlapping a gold term is a boundary error (partly right),
            # otherwise it is a term that does not exist (false positive).
            overlap = any(s < ge and e > gs for gs, ge in gold)
            errors.append({"type": "boundary" if overlap else "false_positive", "span": text[s:e]})
        for s, e in sorted(gold - pred):
            if any(s < pe and e > ps for ps, pe in pred):
                continue  # already counted once, as a boundary error
            errors.append({"type": "false_negative", "span": text[s:e]})
        for err in errors:
            err.update({"id": r["id"], "text": text,
                        "multiword": len(tokenize_with_offsets(err["span"])) > 1,
                        "unseen": err["span"].lower() not in seen})
        out += errors
    return pd.DataFrame(out)


def summarise(df: pd.DataFrame, key: str, n_total: int) -> dict:
    """Counts and shares of each category in ``df[key]``."""
    counts = Counter(df[key]) if len(df) else Counter()
    return {"errors": int(len(df)), "evaluated": n_total,
            "by_category": {k: {"n": v, "share": round(v / max(len(df), 1), 3)} for k, v in counts.most_common()}}


def run(run_dir: Path, ate: bool = False) -> dict:
    """Categorise every test error of one run; write the CSV and the summaries."""
    cfg = json.loads(json.dumps(__import__("yaml").safe_load((run_dir / "config.yaml").read_text())))
    domain = cfg["domain"]
    preds = read_jsonl(run_dir / "test_predictions.jsonl")
    out = Path("results/error_analysis") / run_dir.relative_to("results/runs")
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"run": str(run_dir), "domain": domain}
    md = [f"# Error analysis: `{run_dir.relative_to('results/runs').as_posix()}`\n"]
    if not ate:
        df = categorise_atsc(preds, domain)
        df.to_csv(out / "atsc_errors.csv", index=False)
        summary["atsc"] = summarise(df, "primary", len(preds))
        tags = Counter(t for ts in df["tags"] for t in ts.split("|")) if len(df) else Counter()
        summary["atsc"]["tag_counts"] = dict(tags.most_common())
        summary["atsc"]["confusions"] = dict(Counter(f"{g}->{p}" for g, p in zip(df["gold"], df["pred"])).most_common())
        md.append(f"## Polarity errors: {len(df)} of {len(preds)} aspects\n")
        md.append("| Primary category | n | share |\n|---|---|---|")
        md += [f"| {k} | {v['n']} | {v['share']:.1%} |" for k, v in summary["atsc"]["by_category"].items()]
        md.append("\n## Examples\n")
        for cat in summary["atsc"]["by_category"]:
            md.append(f"### {cat}")
            for _, r in df[df.primary == cat].head(3).iterrows():
                md.append(f"- *{r.text}*  \n  aspect **{r.aspect}**: gold {r.gold}, predicted {r.pred} ({r.confidence:.2f})")
            md.append("")
    else:
        df = categorise_ate(preds, domain)
        df.to_csv(out / "ate_errors.csv", index=False)
        summary["ate"] = summarise(df, "type", sum(len(r["gold"]) for r in preds))
        if len(df):
            summary["ate"]["multiword_share"] = round(float(df["multiword"].mean()), 3)
            summary["ate"]["unseen_share"] = round(float(df["unseen"].mean()), 3)
        md.append(f"## Extraction errors: {len(df)}\n")
        md.append("| Type | n | share |\n|---|---|---|")
        md += [f"| {k} | {v['n']} | {v['share']:.1%} |" for k, v in summary["ate"]["by_category"].items()]
        for t in ("false_positive", "false_negative", "boundary"):
            md.append(f"\n### {t}")
            for _, r in df[df.type == t].head(5).iterrows():
                md.append(f"- **{r.span}** in *{r.text}*")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--ate", action="store_true", help="analyse extraction errors instead of polarity errors")
    args = parser.parse_args()
    print(json.dumps(run(args.run, args.ate), indent=2))
