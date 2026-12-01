"""Build the report: figures from the results files, then report.html -> report.pdf with headless Chrome.

Every figure is regenerated from results/ so the PDF never disagrees with the numbers in the repository.
Run from the project root:  python -m report.build_report [--tag electra-small]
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
BLUE, GREY, RED, GREEN = "#2a5d9f", "#9aa4b2", "#b3362c", "#1d7a4a"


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


def fig_main(tag: str) -> None:
    """Best baseline vs transformer on the three tasks, with 95% CIs."""
    base = json.loads((R / "baselines.json").read_text())
    rows = []
    for d in ("laptops", "restaurants"):
        ate = json.loads((R / "runs" / tag / f"ate_{d}" / "metrics.json").read_text())
        atsc = json.loads((R / "runs" / tag / f"atsc_{d}_pair" / "metrics.json").read_text())
        e2e_name = "abl_joint_laptops_lambda08" if d == "laptops" else "joint_restaurants"
        e2e = json.loads((R / "runs" / tag / e2e_name / "metrics.json").read_text())
        rows += [(f"Extraction\n{d}", base[d]["ate/feature_lr"]["f1"], ate["ate_f1"]),
                 (f"Polarity\n{d}", base[d]["atsc/tfidf_lr"]["macro_f1"], atsc["macro_f1"]),
                 (f"End-to-end\n{d}", base[d]["e2e/feature_lr+tfidf_lr"]["f1"], e2e["e2e_f1"])]
    order = [0, 3, 1, 4, 2, 5]
    labels = [rows[i][0] for i in order]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.6, 2.2))
    ax.bar(x - 0.18, [100 * rows[i][1] for i in order], 0.36, color=GREY, label="best baseline")
    ax.bar(x + 0.18, [100 * rows[i][2] for i in order], 0.36, color=BLUE, label=f"{tag} (fine-tuned)")
    for i, k in enumerate(order):
        ax.text(x[i] + 0.18, 100 * rows[k][2] + 1, f"{100 * rows[k][2]:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("F1 / macro-F1 (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "main_results.png")


def fig_ablations(tag: str) -> None:
    """Δ macro-F1 of each ablation vs the main model, with paired-bootstrap 95% intervals."""
    main = read_jsonl(R / "runs" / tag / "atsc_laptops_pair" / "test_predictions.jsonl")
    ids = [r["id"] for r in main]
    gold = [r["gold"] for r in main]
    stat_main = macro_f1_stat(gold, [r["pred"] for r in main], ids)
    names = {"sentence_only": "aspect not given", "marker": "inline marker", "span_pool": "span pooling",
             "frozen": "frozen encoder", "class_weights": "class weights", "cross_domain": "train on restaurants",
             "both_domains": "train on both domains", "negaug": "negation augmentation"}
    n = len(set(ids))
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(1000)]
    labels, deltas, lo, hi = [], [], [], []
    for key, label in names.items():
        p = R / "runs" / tag / f"abl_atsc_laptops_{key}" / "test_predictions.jsonl"
        if not p.exists():
            continue
        other = macro_f1_stat(gold, [r["pred"] for r in read_jsonl(p)], ids)
        diffs = [100 * (other(b) - stat_main(b)) for b in boots]
        full = np.arange(n)
        labels.append(label)
        deltas.append(100 * (other(full) - stat_main(full)))
        lo.append(np.quantile(diffs, 0.025))
        hi.append(np.quantile(diffs, 0.975))
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    colors = [RED if h < 0 else (GREEN if lw > 0 else GREY) for lw, h in zip(lo, hi, strict=True)]
    ax.errorbar(deltas, y, xerr=[np.array(deltas) - lo, np.array(hi) - deltas], fmt="none", ecolor=colors, elinewidth=1.4)
    ax.scatter(deltas, y, color=colors, zorder=3, s=14)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.set_xlabel("Δ macro-F1 vs main model (points, 95% paired bootstrap)")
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
        ax.set_title(d, fontsize=8)
        ax.set_xlabel("predicted", fontsize=7)
    axes[0].set_ylabel("gold", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "confusion.png")


def fig_errors(tag: str) -> None:
    cats = ["neutral_border", "negation", "mixed_polarity", "contrast", "comparative", "implicit", "unseen_aspect", "other"]
    fig, ax = plt.subplots(figsize=(5.2, 2.0))
    width = 0.38
    for k, (d, col) in enumerate((("laptops", BLUE), ("restaurants", GREY))):
        s = json.loads((R / "error_analysis" / tag / f"atsc_{d}_pair" / "summary.json").read_text())["atsc"]["by_category"]
        vals = [100 * s.get(c, {"share": 0})["share"] for c in cats]
        ax.bar(np.arange(len(cats)) + (k - 0.5) * width, vals, width, color=col, label=d)
    ax.set_xticks(range(len(cats)), [c.replace("_", "\n") for c in cats], fontsize=6.5)
    ax.set_ylabel("% of polarity errors")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "errors.png")


def fig_curves(tag: str) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 2.0))
    for name, label in [("atsc_laptops_pair", "polarity, laptops"), ("atsc_restaurants_pair", "polarity, restaurants"),
                        ("ate_laptops", "extraction, laptops"), ("joint_laptops", "joint λ=0.5, laptops (E2E)"),
                        ("abl_joint_laptops_lambda08", "joint λ=0.8, laptops (E2E)")]:
        p = R / "runs" / tag / name / "metrics.json"
        if p.exists():
            h = json.loads(p.read_text())["history"]
            ax.plot([e["epoch"] for e in h], [100 * e["dev"] for e in h], marker="o", ms=3, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("dev score (%)")
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "curves.png")


def chrome() -> str:
    for c in (shutil.which("chrome"), shutil.which("google-chrome"), shutil.which("chromium"),
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if c and Path(c).exists():
            return c
    raise SystemExit("Chrome/Chromium not found: open report/report.html and print it to PDF.")


def main(tag: str) -> None:
    FIG.mkdir(exist_ok=True)
    for f in (fig_classes, lambda: fig_main(tag), lambda: fig_ablations(tag), lambda: fig_confusion(tag),
              lambda: fig_errors(tag), lambda: fig_curves(tag)):
        f()
        plt.close("all")
    html, pdf = ROOT / "report.html", ROOT / "report.pdf"
    subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.resolve().as_uri()], check=True, capture_output=True, timeout=180)
    shutil.copyfile(pdf, "report.pdf")  # the brief expects report.pdf at the repository root
    print(f"wrote {pdf} and ./report.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="electra-small")
    main(parser.parse_args().tag)
