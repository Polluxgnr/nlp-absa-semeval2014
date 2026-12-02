"""Fine-tune transformer models for ABSA from a YAML config.

Tasks (``task`` in the config)
  atsc   polarity of gold aspects            -> models.advanced.AspectClassifier
  ate    aspect term extraction (BIO)        -> models.advanced.TokenTagger
  joint  extraction + polarity, one encoder  -> models.advanced.JointABSA
  acsa   aspect *category* sentiment (restaurants; implicit aspects), 4 classes incl. "none"

The best epoch on the dev split is kept (early stopping on the dev metric), then
evaluated once on the test split. Everything goes to results/runs/<run_name>/:
config.yaml, metrics.json, test_predictions.jsonl, model.pt (unless save_model: false).

Run:  python -m src.training --config configs/config.yaml [--set key=value ...]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from models.advanced import (
    AspectClassifier,
    JointABSA,
    TokenTagger,
    count_parameters,
    decode_tags,
    encode_aspects,
    encode_tagging,
    load_tokenizer,
)
from models.utils import POL2ID, POLARITIES, set_seed, write_jsonl
from src.augmentation import augment_negation
from src.evaluation import (
    ate_metrics,
    atsc_metrics,
    bootstrap_ci,
    e2e_metrics,
    macro_f1_stat,
    n_units,
    span_f1_stat,
)
from src.preprocessing import CATEGORIES, ate_data, atsc_data, e2e_gold, load_split

ACSA_LABELS = ["none"] + POLARITIES


# ---------------------------------------------------------------------- config
FLOAT_KEYS = {"lr", "head_lr", "weight_decay", "warmup_ratio", "dropout", "max_grad_norm", "tag_loss_weight"}


def load_config(path: str, overrides: list[str] | None = None) -> dict[str, Any]:
    """Read YAML and apply ``key=value`` overrides (values parsed as YAML)."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides or []:
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)
    # YAML 1.1 reads "2e-05" (no dot) as a string; coerce every float hyperparameter explicitly.
    for key in FLOAT_KEYS & cfg.keys():
        cfg[key] = float(cfg[key])
    cfg.setdefault("run_name", f"{cfg['task']}_{cfg['domain']}_{cfg['model_name'].split('/')[-1]}")
    return cfg


def device_of(cfg: dict) -> torch.device:
    """The device from the config, else CUDA when available, else CPU."""
    if cfg.get("device"):
        return torch.device(cfg["device"])
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batches(n: int, size: int, shuffle: bool = False, rng: np.random.Generator | None = None):
    """Yield index arrays of ``size`` (shuffled with ``rng`` during training, in order otherwise)."""
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, size):
        yield idx[i:i + size]


def make_optimizer(model: nn.Module, cfg: dict, total_steps: int):
    """AdamW with linear warmup then linear decay; a separate (higher) LR for new heads.

    * AdamW: Adam with decoupled weight decay, the standard optimiser for fine-tuning transformers.
    * Two learning rates: the encoder is already pretrained and needs small steps to avoid
      forgetting; the heads start from random weights and need larger ones to learn quickly.
    * Warmup: the first updates come from a random head and produce large gradients; ramping
      the LR up over 10% of the steps keeps them from damaging the pretrained weights.
    """
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    groups = [{"params": head, "lr": cfg.get("head_lr", cfg["lr"] * 10)}]
    if enc:
        groups.append({"params": enc, "lr": cfg["lr"]})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.get("weight_decay", 0.01))
    warm = int(total_steps * cfg.get("warmup_ratio", 0.1))

    def lr_lambda(step: int) -> float:
        if step < warm:
            return (step + 1) / max(warm, 1)
        return max(0.0, (total_steps - step) / max(total_steps - warm, 1))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def to_device(enc, device):
    """Move the tensors of an encoded batch to ``device`` (in place)."""
    for f in ("input_ids", "attention_mask", "span_mask", "labels"):
        v = getattr(enc, f)
        if isinstance(v, torch.Tensor):
            setattr(enc, f, v.to(device))
    return enc


# ---------------------------------------------------------------- task: polarity
def _pair_data(cfg: dict, split: str):
    """(examples, label ids, second segment texts, metadata) for atsc / acsa."""
    domains = cfg.get("train_domains", [cfg["domain"]]) if split == "train" else [cfg["domain"]]
    rows = _limit(cfg, [r for d in domains for r in load_split(d, split)])
    if cfg["task"] == "atsc":
        X, y, meta = atsc_data(rows)
        if split == "train" and cfg.get("augment_negation"):  # train only: dev/test stay untouched
            X, y, added = augment_negation(X, y, [m["id"] for m in meta])
            meta = meta + [{"id": f"aug-{i}", "augmented": True} for i in range(added)]
            print(f"negation augmentation: +{added} training examples", flush=True)
        return X, [POL2ID[label] for label in y], None, meta
    X, y, second, meta = [], [], [], []
    for r in rows:  # acsa: one example per (sentence, category)
        gold = {c["category"]: c["polarity"] for c in r["categories"]}
        for cat in CATEGORIES:
            pol = gold.get(cat, "none")
            if pol == "conflict":
                continue
            X.append((r["text"], (0, 0)))
            y.append(ACSA_LABELS.index(pol))
            second.append(cat.replace("/", " or "))
            meta.append({"id": r["id"], "category": cat})
    return X, y, second, meta


def _limit(cfg: dict, rows: list) -> list:
    """Keep only the first ``limit`` rows (quick smoke tests)."""
    return rows[: cfg["limit"]] if cfg.get("limit") else rows


def run_pair_task(cfg: dict) -> dict:
    """Train and evaluate a pair classifier (aspect polarity or category sentiment)."""
    device = device_of(cfg)
    tok = load_tokenizer(cfg["model_name"])
    labels = POLARITIES if cfg["task"] == "atsc" else ACSA_LABELS
    model = AspectClassifier(cfg["model_name"], num_labels=len(labels), pooling=cfg.get("pooling", "cls"),
                             freeze_encoder=cfg.get("freeze_encoder", False), dropout=cfg.get("dropout", 0.1)).to(device)
    mode = cfg.get("input_mode", "pair") if cfg["task"] == "atsc" else "pair"
    data = {s: _pair_data(cfg, s) for s in ("train", "dev", "test")}

    def predict(split: str) -> tuple[list[int], np.ndarray]:
        X, _, second, _ = data[split]
        model.eval()
        probs = []
        with torch.no_grad():
            for idx in batches(len(X), cfg.get("eval_batch_size", 64)):
                enc = encode_aspects(tok, [X[i] for i in idx], mode=mode, max_len=cfg["max_len"],
                                     second=[second[i] for i in idx] if second else None)
                probs.append(torch.softmax(model(to_device(enc, device)), -1).cpu().numpy())
        p = np.concatenate(probs) if probs else np.zeros((0, len(labels)))
        return p.argmax(-1).tolist(), p

    def score(split: str, pred: list[int]) -> float:
        y = data[split][1]
        if cfg["task"] == "atsc":
            return atsc_metrics([labels[i] for i in y], [labels[i] for i in pred])["macro_f1"]
        return _acsa_scores(y, pred)["f1"]

    X, y, second, _ = data["train"]
    weights = None
    # Optional inverse-frequency weights (ablation): neutral is rare, weighting it up trades
    # some accuracy on positive for recall on the minority classes.
    if cfg.get("class_weights"):
        counts = np.bincount(y, minlength=len(labels)) + 1
        weights = torch.tensor(len(y) / (len(labels) * counts), dtype=torch.float, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best = _fit(cfg, model, len(X), lambda idx: (
        to_device(encode_aspects(tok, [X[i] for i in idx], [y[i] for i in idx], mode=mode, max_len=cfg["max_len"],
                                 second=[second[i] for i in idx] if second else None), device)),
        lambda enc: loss_fn(model(enc), enc.labels), lambda: score("dev", predict("dev")[0]))

    pred, probs = predict("test")
    X_te, y_te, second_te, meta = data["test"]
    gold_l, pred_l = [labels[i] for i in y_te], [labels[i] for i in pred]
    if cfg["task"] == "atsc":
        metrics = atsc_metrics(gold_l, pred_l)
        ids = [m["id"] for m in meta]  # resample sentences, not aspects (see macro_f1_stat)
        metrics["macro_f1_ci"] = bootstrap_ci(macro_f1_stat(gold_l, pred_l, ids), n_units(ids))
    else:
        metrics = _acsa_scores(y_te, pred)
    metrics.update(best)
    rows = [{**m, "text": x[0], "span": x[1], "gold": g, "pred": p, "probs": [round(float(v), 4) for v in pr]}
            for m, x, g, p, pr in zip(meta, X_te, gold_l, pred_l, probs)]
    return {"metrics": metrics, "predictions": rows, "model": model, "params": count_parameters(model)}


def _acsa_scores(y: list[int], pred: list[int]) -> dict:
    """Category detection F1 (category present or not) and polarity accuracy on detected gold categories."""
    y, pred = np.array(y), np.array(pred)
    tp = np.sum((y > 0) & (pred > 0)); fp = np.sum((y == 0) & (pred > 0)); fn = np.sum((y > 0) & (pred == 0))
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    both = (y > 0) & (pred > 0)
    return {"f1": float(f1), "detection_precision": float(tp / max(tp + fp, 1)),
            "detection_recall": float(tp / max(tp + fn, 1)),
            "polarity_accuracy": float(np.mean(y[both] == pred[both])) if both.any() else 0.0,
            "joint_accuracy": float(np.mean(y == pred))}


# ---------------------------------------------------------------- task: tagging
def run_tagging_task(cfg: dict) -> dict:
    """ATE (``task: ate``) or joint extraction + polarity (``task: joint``)."""
    device = device_of(cfg)
    tok = load_tokenizer(cfg["model_name"])
    joint = cfg["task"] == "joint"
    Model = JointABSA if joint else TokenTagger
    extra = {} if joint else {"use_crf": cfg.get("use_crf", False)}
    model = Model(cfg["model_name"], freeze_encoder=cfg.get("freeze_encoder", False),
                  dropout=cfg.get("dropout", 0.1), **extra).to(device)
    domains = cfg.get("train_domains", [cfg["domain"]])
    train = _limit(cfg, [r for d in domains for r in load_split(d, "train")])
    dev, test = _limit(cfg, load_split(cfg["domain"], "dev")), _limit(cfg, load_split(cfg["domain"], "test"))
    # Weight of the tagging loss in the joint model; 0.5 treats both tasks as equally important,
    # and the lambda ablation (0.8) tests whether extraction should dominate.
    lam = cfg.get("tag_loss_weight", 0.5)
    tag_loss = nn.CrossEntropyLoss(ignore_index=-100)
    pol_loss = nn.CrossEntropyLoss(ignore_index=-100)

    def encode(rows: list[dict]):
        """Tensors + BIO labels, and for the joint model the aspect masks and polarity labels."""
        texts, spans = ate_data(rows)
        enc = to_device(encode_tagging(tok, texts, spans, cfg["max_len"]), device)
        if not joint:
            return enc, None, None
        return enc, *_aspect_masks(enc, rows, device)

    def step_loss(idx):
        enc, masks, pols = encode([train[i] for i in idx])
        if not joint:
            if model.crf is not None:
                return model.crf_loss(enc)
            logits = model(enc)
            return tag_loss(logits.reshape(-1, 3), enc.labels.reshape(-1))
        # Teacher forcing: the polarity head is trained on gold spans, so early on it does not
        # learn from the tagger's mistakes; at test time it receives the predicted spans.
        tag_logits, pol_logits = model(enc.input_ids, enc.attention_mask, masks)
        loss = lam * tag_loss(tag_logits.reshape(-1, 3), enc.labels.reshape(-1))
        if pols is not None and (pols != -100).any():
            loss = loss + (1 - lam) * pol_loss(pol_logits.reshape(-1, 3), pols.reshape(-1))
        return loss

    def predict(rows: list[dict]) -> tuple[list[list[tuple[int, int]]], list[list[tuple[int, int, str]]], list[list[list[float]]]]:
        model.eval()
        spans_out, triples_out, probs_out = [], [], []
        with torch.no_grad():
            for idx in batches(len(rows), cfg.get("eval_batch_size", 64)):
                chunk = [rows[i] for i in idx]
                enc = to_device(encode_tagging(tok, [r["text"] for r in chunk], None, cfg["max_len"]), device)
                if joint:
                    tags = model(enc.input_ids, enc.attention_mask)[0].argmax(-1).cpu().tolist()
                else:
                    tags = model.predict_tags(enc)
                pred_spans = [decode_tags(r["text"], enc.offsets[b], tags[b]) for b, r in enumerate(chunk)]
                spans_out += pred_spans
                if joint:
                    pseudo = [{**r, "aspects": [{"from": s, "to": e, "polarity": "neutral"} for s, e in sp]}
                              for r, sp in zip(chunk, pred_spans)]
                    masks, _ = _aspect_masks(enc, pseudo, device)
                    if masks.shape[1] == 0:
                        triples_out += [[] for _ in chunk]
                        probs_out += [[] for _ in chunk]
                        continue
                    _, pol_logits = model(enc.input_ids, enc.attention_mask, masks)
                    p = torch.softmax(pol_logits, -1).cpu().numpy()
                    for b, sp in enumerate(pred_spans):
                        triples_out.append([(s, e, POLARITIES[int(p[b, a].argmax())]) for a, (s, e) in enumerate(sp)])
                        probs_out.append([[round(float(v), 4) for v in p[b, a]] for a in range(len(sp))])
        return spans_out, triples_out, probs_out

    def dev_score() -> float:
        spans, triples, _ = predict(dev)
        if joint:
            return e2e_metrics(e2e_gold(dev), triples)["f1"]
        return ate_metrics(ate_data(dev)[1], spans)["f1"]

    best = _fit(cfg, model, len(train), lambda idx: idx, step_loss, dev_score)
    spans, triples, probs = predict(test)
    gold_spans = ate_data(test)[1]
    metrics = {f"ate_{k}": v for k, v in ate_metrics(gold_spans, spans).items()}
    metrics["ate_f1_ci"] = bootstrap_ci(span_f1_stat(gold_spans, spans), len(test))
    if joint:
        gold = e2e_gold(test)
        metrics.update({f"e2e_{k}": v for k, v in e2e_metrics(gold, triples).items()})
        metrics["e2e_f1_ci"] = bootstrap_ci(span_f1_stat(gold, triples), len(test))
        metrics.update(_joint_atsc_on_gold(model, tok, test, cfg, device))
    metrics.update(best)
    rows = [{"id": r["id"], "text": r["text"], "gold": g, "pred": p,
             "gold_triples": gt, "pred_triples": pt, "probs": pr}
            for r, g, p, gt, pt, pr in zip(test, gold_spans, spans, e2e_gold(test),
                                           triples or [[]] * len(test), probs or [[]] * len(test))]
    return {"metrics": metrics, "predictions": rows, "model": model, "params": count_parameters(model)}


def _aspect_masks(enc, rows: list[dict], device):
    """(B, A, T) sub-token masks for every aspect of every sentence, and (B, A) polarity ids."""
    A = max([len(r["aspects"]) for r in rows] + [0])
    T = enc.input_ids.shape[1]
    masks = torch.zeros(len(rows), A, T, device=device)
    pols = torch.full((len(rows), A), -100, dtype=torch.long, device=device)
    for b, r in enumerate(rows):
        for a, asp in enumerate(r["aspects"]):
            for t, (os, oe) in enumerate(enc.offsets[b]):
                if oe > os and os < asp["to"] and oe > asp["from"]:
                    masks[b, a, t] = 1
            if asp["polarity"] in POL2ID:
                pols[b, a] = POL2ID[asp["polarity"]]
    return masks, pols


def _joint_atsc_on_gold(model, tok, rows, cfg, device) -> dict:
    """Polarity accuracy / macro-F1 of the joint model when given the gold aspects."""
    model.eval()
    gold, pred = [], []
    with torch.no_grad():
        for idx in batches(len(rows), cfg.get("eval_batch_size", 64)):
            chunk = [rows[i] for i in idx]
            enc = to_device(encode_tagging(tok, [r["text"] for r in chunk], None, cfg["max_len"]), device)
            masks, pols = _aspect_masks(enc, chunk, device)
            if masks.shape[1] == 0:
                continue
            _, logits = model(enc.input_ids, enc.attention_mask, masks)
            keep = pols != -100
            gold += [POLARITIES[i] for i in pols[keep].cpu().tolist()]
            pred += [POLARITIES[i] for i in logits.argmax(-1)[keep].cpu().tolist()]
    m = atsc_metrics(gold, pred)
    return {"atsc_accuracy": m["accuracy"], "atsc_macro_f1": m["macro_f1"]}


# --------------------------------------------------------------------- training
def _fit(cfg: dict, model: nn.Module, n_train: int, make_batch, loss_of, dev_score) -> dict:
    """Generic loop: AdamW + warmup, gradient clipping, keep the best dev epoch in memory."""
    rng = np.random.default_rng(cfg["seed"])
    bs, epochs = cfg["batch_size"], cfg["epochs"]
    steps = math.ceil(n_train / bs) * epochs
    opt, sched = make_optimizer(model, cfg, steps)
    best = {"best_dev": -1.0, "best_epoch": -1}
    best_state = None
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for idx in batches(n_train, bs, True, rng):
            loss = loss_of(make_batch(idx))
            opt.zero_grad()
            loss.backward()
            # Clipping caps rare exploding gradients (long sentences, early steps) at norm 1.0.
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get("max_grad_norm", 1.0))
            opt.step()
            sched.step()
            total, n = total + loss.item(), n + 1
        dev = dev_score()
        history.append({"epoch": epoch, "train_loss": round(total / max(n, 1), 4), "dev": round(dev, 4)})
        print(f"epoch {epoch}: loss {total / max(n, 1):.4f}  dev {dev:.4f}", flush=True)
        # Early stopping on the dev metric (not the loss): the loss can keep falling while
        # macro-F1 gets worse, and the test set is never used to choose the epoch.
        if dev > best["best_dev"]:
            best = {"best_dev": dev, "best_epoch": epoch}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    best["train_seconds"] = round(time.perf_counter() - t0, 1)
    best["history"] = history
    return best


def main(cfg: dict) -> dict:
    """Run one experiment from its config; save config, metrics, predictions (and weights)."""
    set_seed(cfg["seed"])
    out = Path("results/runs") / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    runner = run_pair_task if cfg["task"] in ("atsc", "acsa") else run_tagging_task
    res = runner(cfg)
    res["metrics"]["parameters"] = res["params"]
    (out / "metrics.json").write_text(json.dumps(res["metrics"], indent=2), encoding="utf-8")
    write_jsonl(res["predictions"], out / "test_predictions.jsonl")
    if cfg.get("save_model", True):
        torch.save({"state_dict": res["model"].state_dict(), "config": cfg}, out / "model.pt")
    print(json.dumps({k: v for k, v in res["metrics"].items() if k != "history"}, indent=2))
    return res["metrics"]


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="override config keys, e.g. --set lr=3e-5 epochs=2")
    args = parser.parse_args()
    main(load_config(args.config, args.set))
