"""Parse the SemEval-2014 Task 4 XML files into clean JSON-lines splits.

Each processed record is one sentence:
    {"id", "domain", "text",
     "aspects":    [{"term", "from", "to", "polarity"}],   # explicit aspect terms
     "categories": [{"category", "polarity"}]}             # restaurants only (implicit aspects)

Choices (documented in the report):
* ``conflict`` polarities are dropped from the polarity tasks, as in most ABSA work,
  but their spans are kept for aspect extraction (they are still aspects).
* A dev split (10% of train sentences, seeded) is carved out for model selection;
  the official test set is only used for final numbers.

Run:  python -m src.preprocessing
"""

from __future__ import annotations

import argparse
import random
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from models.utils import tokenize_with_offsets, write_jsonl

RAW = Path("data/raw")
OUT = Path("data/processed")
FILES = {
    "laptops": {"train": "Laptop_Train_v2.xml", "test": "Laptops_Test_Gold.xml"},
    "restaurants": {"train": "Restaurants_Train_v2.xml", "test": "Restaurants_Test_Gold.xml"},
}
CATEGORIES = ["food", "service", "price", "ambience", "anecdotes/miscellaneous"]


REPAIRED: Counter = Counter()  # offsets fixed per file, reported in stats.json


def parse_xml(path: Path, domain: str) -> list[dict]:
    """Parse one SemEval XML file. Aspect offsets are checked against the text."""
    rows: list[dict] = []
    for sent in ET.parse(path).getroot().iter("sentence"):
        text = sent.findtext("text") or ""
        aspects = []
        for a in sent.iter("aspectTerm"):
            s, e, term = int(a.get("from") or 0), int(a.get("to") or 0), a.get("term") or ""
            if text[s:e] != term:  # repair the rare off-by-n offsets
                found = text.find(term)
                if found < 0:
                    REPAIRED[f"{path.name}:dropped"] += 1
                    continue
                s, e = found, found + len(term)
                REPAIRED[f"{path.name}:repaired"] += 1
            aspects.append({"term": term, "from": s, "to": e, "polarity": a.get("polarity")})
        cats = [{"category": c.get("category"), "polarity": c.get("polarity")}
                for c in sent.iter("aspectCategory")]
        rows.append({"id": sent.get("id"), "domain": domain, "text": text,
                     "aspects": sorted(aspects, key=lambda x: x["from"]), "categories": cats})
    return rows


def split_dev(rows: list[dict], ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Hold out ``ratio`` of sentences as a dev set, reproducibly."""
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_dev = int(len(rows) * ratio)
    dev_ids = set(idx[:n_dev])
    return [r for i, r in enumerate(rows) if i not in dev_ids], [r for i, r in enumerate(rows) if i in dev_ids]


def stats(rows: list[dict]) -> dict:
    """Corpus statistics used in the README and the report."""
    pol = Counter(a["polarity"] for r in rows for a in r["aspects"])
    n_asp = [len(r["aspects"]) for r in rows]
    multi = [r for r in rows if len({a["polarity"] for a in r["aspects"] if a["polarity"] != "conflict"}) > 1]
    multiword = sum(1 for r in rows for a in r["aspects"] if len(tokenize_with_offsets(a["term"])) > 1)
    total = sum(n_asp)
    return {
        "sentences": len(rows),
        "sentences_with_aspects": sum(1 for n in n_asp if n),
        "aspect_terms": total,
        "polarity": dict(pol),
        "multiword_terms_pct": round(100 * multiword / max(total, 1), 1),
        "mixed_polarity_sentences": len(multi),
        "avg_tokens": round(sum(len(tokenize_with_offsets(r["text"])) for r in rows) / max(len(rows), 1), 1),
        "categories": dict(Counter(c["category"] for r in rows for c in r["categories"])),
    }


def load_split(domain: str, split: str, root: Path = OUT) -> list[dict]:
    """Load a processed split, e.g. ``load_split("laptops", "train")``."""
    from models.utils import read_jsonl

    return read_jsonl(root / f"{domain}_{split}.jsonl")


def ate_data(rows: list[dict]) -> tuple[list[str], list[list[tuple[int, int]]]]:
    """Texts and gold aspect spans (conflict aspects included) for extraction."""
    return [r["text"] for r in rows], [[(a["from"], a["to"]) for a in r["aspects"]] for r in rows]


def atsc_data(rows: list[dict]) -> tuple[list[tuple[str, tuple[int, int]]], list[str], list[dict]]:
    """(sentence, span) examples, polarity labels and metadata, conflict dropped."""
    X, y, meta = [], [], []
    for r in rows:
        for a in r["aspects"]:
            if a["polarity"] == "conflict":
                continue
            X.append((r["text"], (a["from"], a["to"])))
            y.append(a["polarity"])
            meta.append({"id": r["id"], "term": a["term"],
                         "n_aspects": len(r["aspects"]),
                         "mixed": len({b["polarity"] for b in r["aspects"]}) > 1})
    return X, y, meta


def e2e_gold(rows: list[dict]) -> list[list[tuple[int, int, str]]]:
    """Gold (start, end, polarity) triples per sentence, conflict dropped."""
    return [[(a["from"], a["to"], a["polarity"]) for a in r["aspects"] if a["polarity"] != "conflict"]
            for r in rows]


def main(dev_ratio: float = 0.1, seed: int = 42) -> dict:
    """Build data/processed/{domain}_{split}.jsonl and return statistics."""
    all_stats: dict = {}
    for domain, files in FILES.items():
        train_full = parse_xml(RAW / files["train"], domain)
        test = parse_xml(RAW / files["test"], domain)
        train, dev = split_dev(train_full, dev_ratio, seed)
        for split, rows in {"train": train, "dev": dev, "test": test}.items():
            write_jsonl(rows, OUT / f"{domain}_{split}.jsonl")
            all_stats[f"{domain}_{split}"] = stats(rows)
    import json

    all_stats["offset_checks"] = dict(REPAIRED) or "all offsets matched the text"
    (OUT / "stats.json").write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    return all_stats


if __name__ == "__main__":
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for k, v in main(args.dev_ratio, args.seed).items():
        print(k, v)
