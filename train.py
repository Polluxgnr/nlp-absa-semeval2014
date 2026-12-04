"""Train and evaluate one model from a YAML config (the entry point the brief asks for).

    python train.py --config configs/config.yaml
    python train.py --config configs/config.yaml --set task=joint domain=restaurants tag_loss_weight=0.7 epochs=8

Every key of the config can be overridden with --set. The run writes config.yaml, metrics.json and
test_predictions.jsonl to results/runs/<run_name>/. The whole experiment suite is scripts/run_experiments.py.
"""

from __future__ import annotations

import argparse
import sys

from src.training import load_config, main

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="override config keys, e.g. --set lr=3e-5 epochs=2")
    args = parser.parse_args()
    main(load_config(args.config, args.set))
