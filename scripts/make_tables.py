"""Collect baselines and transformer runs into report-ready tables with significance tests.

Writes results/tables.md and results/summary.json. Comparisons use a paired bootstrap
on the same test examples (one-sided p-value that system A beats system B):
  * each main transformer vs the best baseline of the same task,
  * each ablation vs the main ATSC model,
  * seed variance (mean ± std) of the main ATSC model.

Run:  python -m scripts.make_tables [--tag electra-small]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from models.utils import read_jsonl
from src.evaluation import macro_f1_stat, paired_bootstrap, span_f1_stat

R = Path("results")


def load_run(tag: str, name: str) -> tuple[dict, list[dict]] | None:
    d = R / "runs" / tag / name
    if not (d / "metrics.json").exists():
        return None
    return json.loads((d / "metrics.json").read_text()), read_jsonl(d / "test_predictions.jsonl")


def fmt(x: float | None, ci=None) -> str:
    if x is None:
        return "–"
    s = f"{100 * x:.1f}"
    return s + (f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if ci else "")


def p_str(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main(tag: str) -> str:
    base = json.loads((R / "baselines.json").read_text())
    md, summary = [f"# Results ({tag})\n", "Scores in %, 95% bootstrap CI in brackets. Test sets of SemEval-2014 Task 4.\n"], {}

    # ---------------------------------------------------------------- ATSC
    md.append("## Aspect polarity (gold aspects): macro-F1 / accuracy\n")
    md.append("| System | Laptops macro-F1 | Laptops acc | Restaurants macro-F1 | Restaurants acc |\n|---|---|---|---|---|")
    for name, label in [("majority", "Majority class"), ("vader", "VADER on aspect window"), ("tfidf_lr", "TF-IDF + LR")]:
        l, r = base["laptops"][f"atsc/{name}"], base["restaurants"][f"atsc/{name}"]
        md.append(f"| {label} | {fmt(l['macro_f1'], l['macro_f1_ci'])} | {fmt(l['accuracy'])} | "
                  f"{fmt(r['macro_f1'], r['macro_f1_ci'])} | {fmt(r['accuracy'])} |")
    cells = []
    for d in ("laptops", "restaurants"):
        run = load_run(tag, f"atsc_{d}_pair")
        cells += [fmt(run[0]["macro_f1"], run[0]["macro_f1_ci"]), fmt(run[0]["accuracy"])] if run else ["–", "–"]
    md.append(f"| **{tag} (sentence, aspect) pair** | " + " | ".join(cells) + " |")
    for d in ("laptops", "restaurants"):
        j = load_run(tag, f"joint_{d}")
        if j:
            summary[f"joint_{d}_atsc_on_gold"] = j[0].get("atsc_macro_f1")
    if any(f"joint_{d}_atsc_on_gold" in summary for d in ("laptops", "restaurants")):
        md.append(f"| {tag} joint model (polarity head, gold spans) | "
                  f"{fmt(summary.get('joint_laptops_atsc_on_gold'))} | – | {fmt(summary.get('joint_restaurants_atsc_on_gold'))} | – |")

    md.append("\n**Significance vs TF-IDF + LR (paired bootstrap on macro-F1):**\n")
    for d in ("laptops", "restaurants"):
        run = load_run(tag, f"atsc_{d}_pair")
        if not run:
            continue
        b = read_jsonl(R / "predictions" / f"atsc_tfidf_lr_{d}.jsonl")
        gold = [x["gold"] for x in run[1]]
        test = paired_bootstrap(macro_f1_stat(gold, [x["pred"] for x in run[1]]),
                                macro_f1_stat(gold, [x["pred"] for x in b]), len(gold))
        summary[f"sig_atsc_{d}"] = test
        md.append(f"- {d}: Δ = {100 * test['delta']:+.1f} points, p = {p_str(test['p_value'])}")

    # ------------------------------------------------------------- ablations
    main_run = load_run(tag, "atsc_laptops_pair")
    if main_run:
        md.append("\n## Ablations (laptops, aspect polarity)\n")
        md.append("| Variant | macro-F1 | accuracy | Δ macro-F1 vs main | p (main better) |\n|---|---|---|---|---|")
        gold = [x["gold"] for x in main_run[1]]
        main_stat = macro_f1_stat(gold, [x["pred"] for x in main_run[1]])
        md.append(f"| Main: (sentence, aspect) pair, CLS pooling | {fmt(main_run[0]['macro_f1'], main_run[0]['macro_f1_ci'])} | "
                  f"{fmt(main_run[0]['accuracy'])} | – | – |")
        labels = {"sentence_only": "No aspect given (sentence only)", "marker": "Aspect marked inline <t>…</t>",
                  "span_pool": "Span pooling instead of CLS", "frozen": "Frozen encoder (heads only)",
                  "class_weights": "Class-weighted loss", "cross_domain": "Trained on restaurants only (cross-domain)",
                  "both_domains": "Trained on laptops + restaurants"}
        for key, label in labels.items():
            run = load_run(tag, f"abl_atsc_laptops_{key}")
            if not run:
                continue
            t = paired_bootstrap(main_stat, macro_f1_stat(gold, [x["pred"] for x in run[1]]), len(gold))
            summary[f"ablation_{key}"] = {"macro_f1": run[0]["macro_f1"], **t}
            md.append(f"| {label} | {fmt(run[0]['macro_f1'], run[0]['macro_f1_ci'])} | {fmt(run[0]['accuracy'])} | "
                      f"{-100 * t['delta']:+.1f} | {p_str(t['p_value'])} |")
        seeds = [load_run(tag, n) for n in ("atsc_laptops_pair", "atsc_laptops_pair_seed1", "atsc_laptops_pair_seed2")]
        f1s = [s[0]["macro_f1"] for s in seeds if s]
        if len(f1s) > 1:
            summary["seed_macro_f1"] = {"mean": float(np.mean(f1s)), "std": float(np.std(f1s, ddof=1)), "n": len(f1s)}
            md.append(f"\nSeed variance of the main model ({len(f1s)} seeds): macro-F1 = "
                      f"{100 * np.mean(f1s):.1f} ± {100 * np.std(f1s, ddof=1):.1f}")

    # ------------------------------------------------------------------- ATE
    md.append("\n## Aspect term extraction: exact-match F1 (precision / recall)\n")
    md.append("| System | Laptops F1 | Laptops P / R | Restaurants F1 | Restaurants P / R |\n|---|---|---|---|---|")
    for name, label in [("lexicon", "Lexicon of training terms"), ("feature_lr", "Feature-based token LR")]:
        l, r = base["laptops"][f"ate/{name}"], base["restaurants"][f"ate/{name}"]
        md.append(f"| {label} | {fmt(l['f1'], l['f1_ci'])} | {fmt(l['precision'])} / {fmt(l['recall'])} | "
                  f"{fmt(r['f1'], r['f1_ci'])} | {fmt(r['precision'])} / {fmt(r['recall'])} |")
    for prefix, label in [("ate", f"{tag} BIO tagger"), ("joint", f"{tag} joint model (tagging head)")]:
        cells = []
        for d in ("laptops", "restaurants"):
            run = load_run(tag, f"{prefix}_{d}")
            m = run[0] if run else {}
            cells += [fmt(m.get("ate_f1"), m.get("ate_f1_ci")), f"{fmt(m.get('ate_precision'))} / {fmt(m.get('ate_recall'))}"]
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md.append("\n**Significance vs feature-based LR (paired bootstrap on span F1):**\n")
    for d in ("laptops", "restaurants"):
        run = load_run(tag, f"ate_{d}")
        if not run:
            continue
        b = read_jsonl(R / "predictions" / f"ate_feature_lr_{d}.jsonl")
        gold = [x["gold"] for x in run[1]]
        t = paired_bootstrap(span_f1_stat(gold, [x["pred"] for x in run[1]]),
                             span_f1_stat(gold, [x["pred"] for x in b]), len(gold))
        summary[f"sig_ate_{d}"] = t
        md.append(f"- {d}: Δ = {100 * t['delta']:+.1f} points, p = {p_str(t['p_value'])}")

    # ------------------------------------------------------------------- E2E
    md.append("\n## End-to-end (aspect span + polarity both correct): F1\n")
    md.append("| System | Laptops | Restaurants |\n|---|---|---|")
    l, r = base["laptops"]["e2e/feature_lr+tfidf_lr"], base["restaurants"]["e2e/feature_lr+tfidf_lr"]
    md.append(f"| Pipeline baseline (feature LR → TF-IDF LR) | {fmt(l['f1'], l['f1_ci'])} | {fmt(r['f1'], r['f1_ci'])} |")
    cells = []
    for d in ("laptops", "restaurants"):
        run = load_run(tag, f"joint_{d}")
        cells.append(fmt(run[0].get("e2e_f1"), run[0].get("e2e_f1_ci")) if run else "–")
    md.append(f"| {tag} joint model | " + " | ".join(cells) + " |")
    lam = load_run(tag, "abl_joint_laptops_lambda08")
    if lam:
        md.append(f"| ablation: tagging loss weight 0.8 (laptops) | {fmt(lam[0].get('e2e_f1'), lam[0].get('e2e_f1_ci'))} | – |")

    # ------------------------------------------------------------------ ACSA
    acsa = load_run(tag, "acsa_restaurants")
    if acsa:
        m = acsa[0]
        md.append("\n## Implicit aspects: category sentiment (restaurants)\n")
        md.append(f"Category detection F1 {fmt(m['f1'])} (P {fmt(m['detection_precision'])}, R {fmt(m['detection_recall'])}); "
                  f"polarity accuracy on correctly detected categories {fmt(m['polarity_accuracy'])}.")

    text = "\n".join(md)
    (R / "tables.md").write_text(text, encoding="utf-8")
    (R / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return text


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="electra-small")
    print(main(parser.parse_args().tag))
