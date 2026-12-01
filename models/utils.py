"""Shared helpers: seeding, tokenisation with character offsets, BIO <-> span conversion."""

from __future__ import annotations

import json
import os
import random
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

Span = tuple[int, int]  # character offsets [start, end)

POLARITIES: list[str] = ["negative", "neutral", "positive"]
POL2ID: dict[str, int] = {p: i for i, p in enumerate(POLARITIES)}
BIO: list[str] = ["O", "B", "I"]
BIO2ID: dict[str, int] = {t: i for i, t in enumerate(BIO)}

# Words, numbers with decimals, and single punctuation marks. Hyphenated and
# apostrophe words stay whole ("built-in", "don't") because aspect terms use them.
_TOKEN_RE = re.compile(r"\w+(?:[-'.]\w+)*|[^\w\s]")


def set_seed(seed: int) -> None:
    """Seed python, numpy and (if installed) torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # baselines run without torch
        pass


def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Split ``text`` into (token, start, end) triples with character offsets."""
    return [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def spans_to_bio(tokens: Sequence[tuple[str, int, int]], spans: Iterable[Span]) -> list[str]:
    """Label each token B/I/O given gold character spans.

    A token is inside a span when it overlaps it; the first overlapping token is B.
    """
    tags = ["O"] * len(tokens)
    for s, e in spans:
        first = True
        for i, (_, ts, te) in enumerate(tokens):
            if ts < e and te > s:
                tags[i] = "B" if first else "I"
                first = False
    return tags


def bio_to_spans(tokens: Sequence[tuple[str, int, int]], tags: Sequence[str]) -> list[Span]:
    """Turn a BIO sequence back into character spans. A stray I starts a new span."""
    spans: list[Span] = []
    start: int | None = None
    end = 0
    for (_, ts, te), tag in zip(tokens, tags):
        if tag == "B" or (tag == "I" and start is None):
            if start is not None:
                spans.append((start, end))
            start, end = ts, te
        elif tag == "I":
            end = te
        else:
            if start is not None:
                spans.append((start, end))
            start = None
    if start is not None:
        spans.append((start, end))
    return spans


def read_jsonl(path: str | Path) -> list[dict]:
    """Read a JSON-lines file into a list of dicts."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: Iterable[dict], path: str | Path) -> None:
    """Write dicts as JSON lines, creating parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def context_window(text: str, span: Span, width: int = 5) -> str:
    """Return the ``width`` words on each side of an aspect span (aspect included)."""
    tokens = tokenize_with_offsets(text)
    idx = [i for i, (_, s, e) in enumerate(tokens) if s < span[1] and e > span[0]]
    if not idx:
        return text
    lo, hi = max(0, idx[0] - width), min(len(tokens), idx[-1] + width + 1)
    return " ".join(t for t, _, _ in tokens[lo:hi])
