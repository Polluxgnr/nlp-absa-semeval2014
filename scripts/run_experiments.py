"""Run the full experiment suite: main models, ablations, extra seeds.

Two profiles share the same suite and differ only in the encoder and its settings:
  local  google/electra-small-discriminator (14M params, CPU friendly)
  colab  roberta-base (125M params, needs a GPU; ~20 min on an A100, ~2 h on a T4)
  large  roberta-large (355M params, main systems only; ~20 min on an A100)

Finished runs (results/runs/<name>/metrics.json exists) are skipped, so the
script can be interrupted and restarted.

Run:  python -m scripts.run_experiments --profile local [--only atsc_laptops_pair]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from src.training import load_config, main

PROFILES = {
    "local": {"model_name": "google/electra-small-discriminator", "lr": 1.0e-4, "head_lr": 1.0e-3,
              "epochs": 5, "batch_size": 16, "tag": "electra-small"},
    "colab": {"model_name": "roberta-base", "lr": 2.0e-5, "head_lr": 2.0e-4,
              "epochs": 5, "batch_size": 16, "tag": "roberta-base"},
    # scale study: same recipe, 355M parameters, the usual lower learning rate for large models
    "large": {"model_name": "roberta-large", "lr": 1.0e-5, "head_lr": 1.0e-4,
              "epochs": 5, "batch_size": 16, "tag": "roberta-large"},
}
# The large profile only runs the main systems (no ablations): it answers "does scale keep helping?".
MAIN_RUNS = ["atsc_laptops_pair", "atsc_restaurants_pair", "ate_laptops", "ate_restaurants",
             "joint_laptops", "joint_restaurants", "acsa_restaurants"]

# name -> overrides. "main" runs exist for both domains; ablations on laptops (the harder domain).
SUITE: dict[str, dict] = {
    # --- main systems
    "atsc_laptops_pair": {"task": "atsc", "domain": "laptops"},
    "atsc_restaurants_pair": {"task": "atsc", "domain": "restaurants"},
    "ate_laptops": {"task": "ate", "domain": "laptops"},
    "ate_restaurants": {"task": "ate", "domain": "restaurants"},
    "joint_laptops": {"task": "joint", "domain": "laptops"},
    "joint_restaurants": {"task": "joint", "domain": "restaurants"},
    # --- ATSC ablations (laptops)
    "abl_atsc_laptops_sentence_only": {"task": "atsc", "domain": "laptops", "input_mode": "sentence"},
    "abl_atsc_laptops_marker": {"task": "atsc", "domain": "laptops", "input_mode": "marker"},
    "abl_atsc_laptops_span_pool": {"task": "atsc", "domain": "laptops", "pooling": "span"},
    "abl_atsc_laptops_frozen": {"task": "atsc", "domain": "laptops", "freeze_encoder": True},
    "abl_atsc_laptops_class_weights": {"task": "atsc", "domain": "laptops", "class_weights": True},
    "abl_atsc_laptops_cross_domain": {"task": "atsc", "domain": "laptops", "train_domains": ["restaurants"]},
    "abl_atsc_laptops_both_domains": {"task": "atsc", "domain": "laptops", "train_domains": ["laptops", "restaurants"]},
    # --- joint ablation: weight of the tagging loss
    "abl_joint_laptops_lambda08": {"task": "joint", "domain": "laptops", "tag_loss_weight": 0.8},
    # --- seeds for the main ATSC model (variance)
    "atsc_laptops_pair_seed1": {"task": "atsc", "domain": "laptops", "seed": 1},
    "atsc_laptops_pair_seed2": {"task": "atsc", "domain": "laptops", "seed": 2},
    # --- improvements driven by the error analysis
    "abl_ate_laptops_crf": {"task": "ate", "domain": "laptops", "use_crf": True},          # boundary errors
    "abl_ate_restaurants_crf": {"task": "ate", "domain": "restaurants", "use_crf": True},
    "abl_atsc_laptops_negaug": {"task": "atsc", "domain": "laptops", "augment_negation": True},  # negation errors
    "abl_atsc_restaurants_negaug": {"task": "atsc", "domain": "restaurants", "augment_negation": True},
    # --- implicit aspects: category sentiment (restaurants only)
    "acsa_restaurants": {"task": "acsa", "domain": "restaurants", "epochs": 3},
}


def run_suite(profile: str, only: list[str] | None = None, save_models: tuple[str, ...] = ("joint_", "acsa_")) -> list[str]:
    """Run every (selected) experiment; a failing run is reported and skipped so one bug cannot waste a GPU session.

    Returns the names of the failed runs.
    """
    prof = PROFILES[profile]
    failed: list[str] = []
    for name, over in SUITE.items():
        if only and name not in only:
            continue
        run_name = f"{prof['tag']}/{name}"
        if (Path("results/runs") / run_name / "metrics.json").exists():
            print(f"skip {run_name}")
            continue
        overrides = [f"{k}={json.dumps(v)}" for k, v in {**prof, **over}.items() if k != "tag"]
        overrides += [f"run_name={run_name}", f"save_model={json.dumps(name.startswith(save_models))}"]
        print(f"\n===== {run_name}", flush=True)
        t0 = time.perf_counter()
        try:
            main(load_config("configs/config.yaml", overrides))
        except Exception:  # noqa: BLE001 - keep the suite going, report at the end
            traceback.print_exc()
            print(f"===== FAILED {run_name}", flush=True)
            failed.append(run_name)
            continue
        print(f"===== done {run_name} in {time.perf_counter() - t0:.0f}s", flush=True)
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=PROFILES, default="local")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    only = args.only or (MAIN_RUNS if args.profile == "large" else None)
    failed = run_suite(args.profile, only)
    if failed:
        sys.exit(f"{len(failed)} run(s) failed: {', '.join(failed)}")
