"""Build the report: figures from the results files, then report.html -> report.pdf with headless Chrome.

Every figure is regenerated from results/ so the PDF never disagrees with the numbers in the repository.
Run from the project root:  python -m report.build_report [--tag roberta-base]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from models.utils import POLARITIES, read_jsonl  # noqa: E402
from src.evaluation import macro_f1_stat, polarity_confusion  # noqa: E402

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
R = Path("results")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})
BLUE, LIGHT, GREY, RED, GREEN = "#2a5d9f", "#86acd9", "#9aa4b2", "#b3362c", "#1d7a4a"
ABLATIONS = {"sentence_only": "aspect not given", "marker": "inline marker", "span_pool": "span pooling",
             "frozen": "frozen encoder", "class_weights": "class weights", "cross_domain": "train on restaurants",
             "both_domains": "train on both domains", "negaug": "negation augmentation"}


def fig_classes() -> None:
    """Polarity distribution per split: the reason for macro-F1."""
    stats = json.loads(Path("data/processed/stats.json").read_text())
    splits = [f"{d}_{s}" for d in ("laptops", "restaurants") for s in ("train", "test")]
    fig, ax = plt.subplots(figsize=(5.2, 1.9))
    left = np.zeros(len(splits))
    for pol, col in zip(["positive", "negative", "neutral", "conflict"], [GREEN, RED, GREY, "#d0a000"], strict=True):
        vals = np.array([stats[s]["polarity"].get(pol, 0) for s in splits], dtype=float)
        tot = np.array([sum(stats[s]["polarity"].values()) for s in splits])
        ax.barh(splits, 100 * vals / tot, left=left, color=col, label=pol)
        left += 100 * vals / tot
    ax.set_xlabel("% of aspect terms")
    ax.legend(ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "classes.png")


def _metric(tag: str, run: str, key: str) -> float:
    return json.loads((R / "runs" / tag / run / "metrics.json").read_text())[key]


def _main_scores(tag: str, d: str) -> list[float]:
    """Extraction F1, polarity macro-F1, end-to-end F1 of the configuration reported for this encoder."""
    e2e_run = "abl_joint_laptops_lambda08" if (tag == "electra-small" and d == "laptops") else f"joint_{d}"
    return [_metric(tag, f"ate_{d}", "ate_f1"), _metric(tag, f"atsc_{d}_pair", "macro_f1"),
            _metric(tag, e2e_run, "e2e_f1")]


def fig_main(tags: tuple[str, ...]) -> None:
    """Best non-LLM baseline vs each fine-tuned encoder on the three tasks."""
    base = json.loads((R / "baselines.json").read_text())
    labels: list[str] = []
    series: dict[str, list[float]] = {"best baseline": [], **{t: [] for t in tags}}
    for k, task in enumerate(("Extraction", "Polarity", "End-to-end")):
        for d in ("laptops", "restaurants"):
            labels.append(f"{task}\n{d}")
            series["best baseline"].append([base[d]["ate/feature_lr"]["f1"], base[d]["atsc/tfidf_lr"]["macro_f1"],
                                            base[d]["e2e/feature_lr+tfidf_lr"]["f1"]][k])
            for t in tags:
                series[t].append(_main_scores(t, d)[k])
    x = np.arange(len(labels))
    w = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(5.8, 2.3))
    for i, (name, vals) in enumerate(series.items()):
        bars = ax.bar(x + (i - (len(series) - 1) / 2) * w, [100 * v for v in vals], w, color=[GREY, LIGHT, BLUE][i],
                      label=name if i == 0 else f"{name} (fine-tuned)")
        if i == len(series) - 1:
            ax.bar_label(bars, fmt="%.1f", fontsize=5.8, padding=1)
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("F1 / macro-F1 (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(FIG / "main_results.png")


def _ablation_deltas(tag: str) -> tuple[list[str], list[float], list[float], list[float]]:
    """Δ macro-F1 of each ablation vs the main model, with two-sided paired-bootstrap 95% intervals."""
    main = read_jsonl(R / "runs" / tag / "atsc_laptops_pair" / "test_predictions.jsonl")
    ids = [r["id"] for r in main]
    gold = [r["gold"] for r in main]
    stat_main = macro_f1_stat(gold, [r["pred"] for r in main], ids)
    n = len(set(ids))
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(1000)]
    full = np.arange(n)
    labels, deltas, lo, hi = [], [], [], []
    for key, label in ABLATIONS.items():
        p = R / "runs" / tag / f"abl_atsc_laptops_{key}" / "test_predictions.jsonl"
        if not p.exists():
            continue
        other = macro_f1_stat(gold, [r["pred"] for r in read_jsonl(p)], ids)
        diffs = [100 * (other(b) - stat_main(b)) for b in boots]
        labels.append(label)
        deltas.append(100 * (other(full) - stat_main(full)))
        lo.append(float(np.quantile(diffs, 0.025)))
        hi.append(float(np.quantile(diffs, 0.975)))
    return labels, deltas, lo, hi


def fig_ablations(tags: tuple[str, ...]) -> None:
    """One row per ablation, one point per encoder; the frozen RoBERTa (−50) is clipped and labelled."""
    fig, ax = plt.subplots(figsize=(5.4, 2.7))
    xmin = -30
    labels: list[str] = []
    for k, (tag, col) in enumerate(zip(tags, (LIGHT, BLUE), strict=False)):
        labels, deltas, lo, hi = _ablation_deltas(tag)
        y = np.arange(len(labels))[::-1] + (0.17 if k == 0 else -0.17)
        d = np.clip(deltas, xmin + 0.5, None)
        ax.errorbar(d, y, xerr=[np.clip(d - np.array(lo), 0, None), np.clip(np.array(hi) - d, 0, None)], fmt="o", ms=3.5, color=col,
                    ecolor=col, elinewidth=1.2, label=tag)
        for yi, di in zip(y, deltas, strict=True):
            if di < xmin:
                ax.annotate(f"{di:.1f} ←", xy=(xmin + 1.5, yi), fontsize=6.5, va="center", color=col)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(np.arange(len(labels))[::-1], labels, fontsize=7.5)
    ax.set_xlim(xmin, 12)
    ax.set_xlabel("Δ macro-F1 vs main model (points, 95% paired bootstrap)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "ablations.png")


def fig_confusion(tag: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.2))
    for ax, d in zip(axes, ("laptops", "restaurants"), strict=True):
        rows = read_jsonl(R / "runs" / tag / f"atsc_{d}_pair" / "test_predictions.jsonl")
        cm = polarity_confusion([r["gold"] for r in rows], [r["pred"] for r in rows])
        ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        short = [p[:3] for p in POLARITIES]
        ax.set_xticks(range(3), short)
        ax.set_yticks(range(3), short)
        ax.set_title(f"{d} ({tag})", fontsize=8)
        ax.set_xlabel("predicted", fontsize=7)
    axes[0].set_ylabel("gold", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "confusion.png")


def fig_errors(tags: tuple[str, ...]) -> None:
    """Polarity errors per primary category (both domains summed) for each encoder: what scale fixes."""
    cats = ["neutral_border", "negation", "mixed_polarity", "contrast", "comparative", "implicit", "unseen_aspect", "other"]
    fig, ax = plt.subplots(figsize=(5.2, 2.0))
    width = 0.38
    for k, (tag, col) in enumerate(zip(tags, (LIGHT, BLUE), strict=False)):
        tot = dict.fromkeys(cats, 0)
        for d in ("laptops", "restaurants"):
            s = json.loads((R / "error_analysis" / tag / f"atsc_{d}_pair" / "summary.json").read_text())
            for c in cats:
                tot[c] += s["atsc"]["by_category"].get(c, {"n": 0})["n"]
        ax.bar(np.arange(len(cats)) + (k - 0.5) * width, [tot[c] for c in cats], width, color=col,
               label=f"{tag} ({sum(tot.values())} errors)")
    ax.set_xticks(range(len(cats)), [c.replace("_", "\n") for c in cats], fontsize=6.5)
    ax.set_ylabel("polarity errors")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "errors.png")


def fig_curves(tags: tuple[str, ...]) -> None:
    fig, axes = plt.subplots(1, len(tags), figsize=(5.6, 2.0), sharey=True, squeeze=False)
    for ax, tag in zip(axes[0], tags, strict=True):
        for name, label in [("atsc_laptops_pair", "polarity, lap."), ("atsc_restaurants_pair", "polarity, rest."),
                            ("ate_laptops", "extraction, lap."), ("joint_laptops", "joint E2E, lap."),
                            ("joint_restaurants", "joint E2E, rest.")]:
            p = R / "runs" / tag / name / "metrics.json"
            if p.exists():
                h = json.loads(p.read_text())["history"]
                ax.plot([e["epoch"] for e in h], [100 * e["dev"] for e in h], marker="o", ms=2.5, label=label)
        ax.set_title(tag, fontsize=8)
        ax.set_xlabel("epoch")
    axes[0][0].set_ylabel("dev score (%)")
    axes[0][-1].legend(fontsize=5.8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "curves.png")


def chrome() -> str:
    for c in (shutil.which("chrome"), shutil.which("google-chrome"), shutil.which("chromium"),
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if c and Path(c).exists():
            return c
    raise SystemExit("Chrome/Chromium not found: open report/report.html and print it to PDF.")


def main(tag: str, small: str = "electra-small") -> None:
    FIG.mkdir(exist_ok=True)
    tags = (small, tag) if (R / "runs" / tag).exists() and tag != small else (small,)
    for f in (fig_classes, lambda: fig_main(tags), lambda: fig_ablations(tags), lambda: fig_confusion(tags[-1]),
              lambda: fig_errors(tags), lambda: fig_curves(tags)):
        f()
        plt.close("all")
    for name in ("report", "slides"):  # the paper, and the deck used in the video
        html, pdf = ROOT / f"{name}.html", ROOT / f"{name}.pdf"
        subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", html.resolve().as_uri()], check=True, capture_output=True, timeout=180)
    shutil.copyfile(ROOT / "report.pdf", "report.pdf")  # the brief expects report.pdf at the repository root
    print("wrote report.pdf and report/slides.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="roberta-base", help="main encoder (electra-small is always shown beside it)")
    main(parser.parse_args().tag)
