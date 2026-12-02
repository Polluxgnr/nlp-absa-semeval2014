"""End-to-end ABSA inference used by the demo and the CLI.

``ABSAPipeline`` loads the best available system for a domain:
  1. a trained joint transformer (results/runs/<tag>/joint_<domain>/model.pt), or
  2. the baseline pipeline (feature tagger + TF-IDF classifier), trained once and cached.
For restaurants it can also load the category model (implicit aspects).

It returns aspects with spans, polarity and probabilities, an occlusion-based word
importance explanation, and an aggregate view over many reviews.

CLI:  python -m src.inference --domain laptops "The battery is great but the screen is dim."
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from models.utils import POLARITIES, Span, tokenize_with_offsets

RUNS = Path("results/runs")
CACHE = Path("results/cache")
MAX_CHARS = 1000


@dataclass
class Aspect:
    """One extracted aspect with its predicted polarity and class probabilities."""
    term: str
    start: int
    end: int
    polarity: str
    probs: dict[str, float] = field(default_factory=dict)


@dataclass
class Analysis:
    """Everything the demo shows for one review."""
    text: str
    aspects: list[Aspect]
    categories: list[dict]
    model: str
    millis: float
    warnings: list[str]


def find_run(task: str, domain: str) -> Path | None:
    """Most recently trained run directory with a saved model for ``task``/``domain``."""
    cands = sorted(RUNS.glob(f"*/{task}_{domain}/model.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0].parent if cands else None


class ABSAPipeline:
    """Aspect extraction + polarity for one domain, with graceful fallback to baselines."""

    def __init__(self, domain: str = "laptops", prefer: str = "transformer") -> None:
        self.domain = domain
        self.joint = self.tok = self.cfg = None
        self.acsa = None
        run = find_run("joint", domain) if prefer == "transformer" else None
        if run is not None:
            self._load_joint(run)
            self.name = f"Joint {self.cfg['model_name']} (multi-task)"
        else:
            self._load_baselines()
            self.name = "Baseline: feature tagger + TF-IDF logistic regression"
        if domain == "restaurants" and prefer == "transformer":
            acsa_run = find_run("acsa", domain)
            if acsa_run is not None:
                self._load_acsa(acsa_run)

    # ------------------------------------------------------------------ loading
    def _load_joint(self, run: Path) -> None:
        import torch

        from models.advanced import JointABSA, load_tokenizer

        ckpt = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
        self.cfg = ckpt["config"]
        self.tok = load_tokenizer(self.cfg["model_name"])
        self.joint = JointABSA(self.cfg["model_name"])
        self.joint.load_state_dict(ckpt["state_dict"])
        self.joint.eval()

    def _load_acsa(self, run: Path) -> None:
        import torch

        from models.advanced import AspectClassifier, load_tokenizer

        ckpt = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = AspectClassifier(cfg["model_name"], num_labels=4, pooling=cfg.get("pooling", "cls"))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        self.acsa = (model, load_tokenizer(cfg["model_name"]), cfg)

    def _load_baselines(self) -> None:
        path = CACHE / f"baseline_{self.domain}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                self.tagger, self.clf = pickle.load(f)
            return
        from models.baseline import FeatureTagger, TfidfAspectClassifier
        from src.preprocessing import ate_data, atsc_data, load_split

        rows = load_split(self.domain, "train") + load_split(self.domain, "dev")
        self.tagger = FeatureTagger().fit(*ate_data(rows))
        X, y, _ = atsc_data(rows)
        self.clf = TfidfAspectClassifier().fit(X, y)
        CACHE.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump((self.tagger, self.clf), f)

    # ---------------------------------------------------------------- core API
    def model_size(self) -> dict:
        """Parameter count and approximate size in MB (fp32)."""
        if self.joint is not None:
            from models.advanced import count_parameters

            n = count_parameters(self.joint)
            if self.acsa:
                n += count_parameters(self.acsa[0])
            return {"parameters": n, "megabytes": round(n * 4 / 1e6, 1)}
        n = self.clf.clf.coef_.size + self.tagger.clf.coef_.size
        return {"parameters": int(n), "megabytes": round(n * 8 / 1e6, 1)}

    def extract(self, text: str) -> list[Span]:
        """Aspect spans from the joint model, or from the baseline tagger without weights."""
        if self.joint is None:
            return self.tagger.predict([text])[0]
        import torch

        from models.advanced import decode_tags, encode_tagging

        enc = encode_tagging(self.tok, [text], None, self.cfg["max_len"])
        with torch.no_grad():
            tags = self.joint(enc.input_ids, enc.attention_mask)[0].argmax(-1)[0].tolist()
        return decode_tags(text, enc.offsets[0], tags)

    def polarity(self, text: str, spans: list[Span]) -> np.ndarray:
        """(n_spans, 3) probabilities in POLARITIES order."""
        if not spans:
            return np.zeros((0, 3))
        if self.joint is None:
            probs = self.clf.predict_proba([(text, s) for s in spans])
            order = [list(self.clf.clf.classes_).index(p) for p in POLARITIES]
            return probs[:, order]
        import torch

        from models.advanced import encode_tagging

        enc = encode_tagging(self.tok, [text], None, self.cfg["max_len"])
        T = enc.input_ids.shape[1]
        masks = torch.zeros(1, len(spans), T)
        for a, (s, e) in enumerate(spans):
            for t, (os, oe) in enumerate(enc.offsets[0]):
                if oe > os and os < e and oe > s:
                    masks[0, a, t] = 1
        with torch.no_grad():
            _, logits = self.joint(enc.input_ids, enc.attention_mask, masks)
        return torch.softmax(logits[0], -1).numpy()

    def categories(self, text: str) -> list[dict]:
        """Implicit aspects: present restaurant categories and their polarity."""
        if not self.acsa:
            return []
        import torch

        from models.advanced import encode_aspects
        from src.preprocessing import CATEGORIES
        from src.training import ACSA_LABELS

        model, tok, cfg = self.acsa
        names = [c.replace("/", " or ") for c in CATEGORIES]
        enc = encode_aspects(tok, [(text, (0, 0))] * len(names), mode="pair", max_len=cfg["max_len"], second=names)
        with torch.no_grad():
            p = torch.softmax(model(enc), -1).numpy()
        out = []
        for cat, row in zip(CATEGORIES, p):
            label = ACSA_LABELS[int(row.argmax())]
            if label != "none":
                out.append({"category": cat, "polarity": label, "confidence": round(float(row.max()), 3)})
        return out

    def analyze(self, text: str) -> Analysis:
        """Validate the input, then extract aspects and classify their polarity."""
        warnings: list[str] = []
        text = (text or "").strip()
        if not text:
            raise ValueError("Please enter a review: the text is empty.")
        if len(text) > MAX_CHARS:
            warnings.append(f"The review was cut to its first {MAX_CHARS} characters.")
            text = text[:MAX_CHARS]
        if not re.search(r"[A-Za-z]", text):
            raise ValueError("The text contains no letters. The model only reads English reviews.")
        t0 = time.perf_counter()
        spans = self.extract(text)
        probs = self.polarity(text, spans)
        aspects = [Aspect(text[s:e], s, e, POLARITIES[int(p.argmax())],
                          {k: round(float(v), 3) for k, v in zip(POLARITIES, p)}) for (s, e), p in zip(spans, probs)]
        cats = self.categories(text)
        ms = (time.perf_counter() - t0) * 1000
        if not aspects and not cats:
            warnings.append("No aspect was found. Try naming a product feature (battery, screen, service, food...).")
        return Analysis(text, aspects, cats, self.name, round(ms, 1), warnings)

    def explain(self, text: str, span: Span) -> list[tuple[str, float]]:
        """Occlusion importance: drop in the predicted polarity's probability when each word is removed.

        Positive values = the word supports the prediction. Model-agnostic and faithful by
        construction (it measures the model's own behaviour), at the cost of one forward pass per word.
        """
        base = self.polarity(text, [span])[0]
        k = int(base.argmax())
        out = []
        for word, s, e in tokenize_with_offsets(text):
            if s < span[1] and e > span[0]:
                out.append((word, 0.0))  # the aspect itself is never removed
                continue
            new = text[:s] + text[e:]
            shift = e - s if e <= span[0] else 0
            p = self.polarity(new, [(span[0] - shift, span[1] - shift)])[0]
            out.append((word, round(float(base[k] - p[k]), 4)))
        return out


def normalise_term(term: str) -> str:
    """Group surface variants: lowercase, collapse spaces, strip a plural 's'."""
    t = re.sub(r"\s+", " ", term.lower()).strip()
    return t[:-1] if t.endswith("s") and not t.endswith("ss") and len(t) > 3 else t


def aggregate(results: list[Analysis]) -> list[dict]:
    """Aspect-level opinion summary across many reviews, most mentioned first."""
    agg: dict[str, dict] = defaultdict(lambda: {"positive": 0, "negative": 0, "neutral": 0, "examples": []})
    for r in results:
        for a in r.aspects:
            row = agg[normalise_term(a.term)]
            row[a.polarity] += 1
            if len(row["examples"]) < 3:
                row["examples"].append(r.text)
        for c in r.categories:
            row = agg[f"[{c['category']}]"]
            row[c["polarity"]] += 1
    rows = [{"aspect": k, **v, "mentions": v["positive"] + v["negative"] + v["neutral"],
             "net": v["positive"] - v["negative"]} for k, v in agg.items()]
    return sorted(rows, key=lambda r: -r["mentions"])


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text")
    parser.add_argument("--domain", default="laptops", choices=["laptops", "restaurants"])
    parser.add_argument("--baseline", action="store_true", help="force the baseline pipeline")
    args = parser.parse_args()
    pipe = ABSAPipeline(args.domain, prefer="baseline" if args.baseline else "transformer")
    print(json.dumps(asdict(pipe.analyze(args.text)), indent=2))
