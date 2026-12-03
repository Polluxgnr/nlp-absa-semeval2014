"""Hyperparameter tuning on the development set (never on test).

For each task and domain we train a small grid of configurations, pick the one with the best **dev** score
(the same criterion used for early stopping), and only then read its test score. Every grid point is a normal
run under results/runs/tune/<tag>/..., so it is skipped when already finished and can be inspected later.

Grids are small on purpose: the test sets are small (one or two points is noise, see the report), so a wide
search would mostly fit the dev set. We tune the knobs our ablations showed to matter.

Run:  python -m scripts.tune --profile colab        (about 30 minutes on an A100)
      python -m scripts.tune --profile local        (ELECTRA-small on CPU, a few hours)
Output: results/tuning_<tag>.json and a Markdown table in results/tuning_<tag>.md
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

from scripts.run_experiments import PROFILES
from src.training import load_config, main

# task -> grid of {key: [values]}; every combination is trained for each domain.
# Learning rates are given as multiples of the profile's recipe LR, so one grid serves every encoder
# (1e-4 for ELECTRA-small, 2e-5 for RoBERTa-base).
GRIDS: dict[str, dict[str, list]] = {
    # learning rate around the recipe, and the pooling that won the RoBERTa ablation
    "atsc": {"lr_x": [0.5, 1.0, 1.5], "pooling": ["cls", "span"]},
    # taggers usually like a slightly higher learning rate
    "ate": {"lr_x": [1.0, 1.5, 2.5]},
    # the loss weight was encoder-dependent in the ablation, and the joint curves were still rising at epoch 5
    "joint": {"tag_loss_weight": [0.3, 0.5, 0.7], "epochs": [5, 8]},
}
# On CPU the 8-epoch joint runs cost hours: the local profile only tunes λ.
CPU_JOINT_GRID = {"tag_loss_weight": [0.3, 0.5, 0.7]}


def resolve(point: dict, prof: dict) -> dict:
    """Turn a grid point into config overrides (``lr_x`` becomes an absolute learning rate)."""
    out = {k: v for k, v in point.items() if k != "lr_x"}
    if "lr_x" in point:
        out["lr"] = float(f"{prof['lr'] * point['lr_x']:.2e}")
    return out


def grid_points(grid: dict[str, list]) -> list[dict]:
    """Every combination of the grid's values, as a list of dicts."""
    keys = list(grid)
    return [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*(grid[k] for k in keys))]


def point_name(task: str, domain: str, point: dict) -> str:
    """Run directory name that encodes the grid point."""
    return f"{task}_{domain}_" + "_".join(f"{k}={v}" for k, v in point.items())


def test_score(task: str, m: dict) -> float:
    """The test metric that matches the task's dev selection criterion."""
    return float(m[{"atsc": "macro_f1", "ate": "ate_f1", "joint": "e2e_f1"}[task]])


def tune(profile: str, tasks: list[str], domains: list[str]) -> dict:
    """Train every grid point (skipping finished ones) and select the best on dev."""
    prof = PROFILES[profile]
    report: dict = {"profile": profile, "tag": prof["tag"], "selection": "best dev score", "results": {}}
    for task, domain in itertools.product(tasks, domains):
        rows = []
        grid = CPU_JOINT_GRID if (task == "joint" and profile == "local") else GRIDS[task]
        for point in (resolve(p, prof) for p in grid_points(grid)):
            run_name = f"tune/{prof['tag']}/{point_name(task, domain, point)}"
            path = Path("results/runs") / run_name / "metrics.json"
            if not path.exists():
                cfg = {**prof, "task": task, "domain": domain, **point}
                overrides = [f"{k}={json.dumps(v)}" for k, v in cfg.items() if k != "tag"]
                overrides += [f"run_name={json.dumps(run_name)}", "save_model=false"]
                print(f"\n===== {run_name}", flush=True)
                try:
                    main(load_config("configs/config.yaml", overrides))
                except Exception as err:  # noqa: BLE001 - one bad point must not stop the grid
                    print(f"===== FAILED {run_name}: {err}", flush=True)
                    continue
            m = json.loads(path.read_text())
            rows.append({"config": point, "dev": m["best_dev"], "test": test_score(task, m),
                         "best_epoch": m.get("best_epoch")})
        if rows:
            best = max(rows, key=lambda r: r["dev"])  # selected on dev only
            report["results"][f"{task}_{domain}"] = {"grid": rows, "selected": best}
    return report


def to_markdown(report: dict) -> str:
    """Markdown table of the grid, selected point in bold."""
    md = [f"# Hyperparameter tuning ({report['tag']})\n",
          "Every configuration is trained once; the one with the best **dev** score is selected (bold), and only "
          "its test score is reported in the paper. Test scores of the other points are shown for transparency.\n"]
    for key, res in report["results"].items():
        md.append(f"\n## {key}\n\n| config | dev | test | best epoch |\n|---|---|---|---|")
        for r in sorted(res["grid"], key=lambda r: -r["dev"]):
            cfg = ", ".join(f"{k}={v}" for k, v in r["config"].items())
            mark = "**" if r == res["selected"] else ""
            md.append(f"| {mark}{cfg}{mark} | {100 * r['dev']:.1f} | {100 * r['test']:.1f} | {r['best_epoch']} |")
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=PROFILES, default="colab")
    parser.add_argument("--tasks", nargs="*", default=list(GRIDS))
    parser.add_argument("--domains", nargs="*", default=["laptops", "restaurants"])
    args = parser.parse_args()
    rep = tune(args.profile, args.tasks, args.domains)
    tag = rep["tag"]
    Path(f"results/tuning_{tag}.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    Path(f"results/tuning_{tag}.md").write_text(to_markdown(rep), encoding="utf-8")
    print(to_markdown(rep))
