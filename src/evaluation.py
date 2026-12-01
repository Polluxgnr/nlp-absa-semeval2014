"""Metrics, confidence intervals and significance tests for the three ABSA sub-tasks.

* Aspect term extraction (ATE): exact-match span precision / recall / F1.
* Aspect term sentiment classification (ATSC): accuracy and macro-F1 on gold aspects.
* End-to-end (E2E): a predicted (span, polarity) pair is correct only when both match.

Uncertainty: percentile bootstrap over sentences (ATE, E2E) or aspects (ATSC),
and a paired bootstrap test to compare two systems on the same examples.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix

from models.utils import POLARITIES, Span


# --------------------------------------------------------------------------- ATE
def span_counts(gold: Sequence[Sequence[tuple]], pred: Sequence[Sequence[tuple]]) -> np.ndarray:
    """Per-sentence (true positives, n_pred, n_gold) as an (N, 3) array."""
    rows = []
    for g, p in zip(gold, pred):
        gs, ps = set(map(tuple, g)), set(map(tuple, p))
        rows.append((len(gs & ps), len(ps), len(gs)))
    return np.array(rows, dtype=float).reshape(-1, 3)


def prf_from_counts(counts: np.ndarray) -> dict[str, float]:
    """Micro precision/recall/F1 from summed span counts."""
    tp, n_pred, n_gold = counts.sum(axis=0)
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": float(p), "recall": float(r), "f1": float(f)}


def ate_metrics(gold: Sequence[Sequence[Span]], pred: Sequence[Sequence[Span]]) -> dict[str, float]:
    """Exact-match span P/R/F1 for aspect term extraction."""
    return prf_from_counts(span_counts(gold, pred))


def e2e_metrics(gold: Sequence[Sequence[tuple[int, int, str]]],
                pred: Sequence[Sequence[tuple[int, int, str]]]) -> dict[str, float]:
    """End-to-end F1 on (start, end, polarity) triples. Same counting as ATE."""
    return prf_from_counts(span_counts(gold, pred))  # tuples compare all three fields


# -------------------------------------------------------------------------- ATSC
def _encode(labels: Sequence[str]) -> np.ndarray:
    """Map polarity strings to 0..2 (unknown labels to -1)."""
    index = {p: i for i, p in enumerate(POLARITIES)}
    return np.array([index.get(x, -1) for x in labels], dtype=int)


def _macro_f1(t: np.ndarray, p: np.ndarray) -> float:
    """Macro-F1 over the three polarities on integer-encoded labels (fast, numpy only)."""
    f1s = []
    for c in range(len(POLARITIES)):
        tp = np.sum((t == c) & (p == c))
        fp = np.sum((t != c) & (p == c))
        fn = np.sum((t == c) & (p != c))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f1s))


def atsc_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, float]:
    """Accuracy and macro-F1 over the three polarities."""
    t, p = _encode(y_true), _encode(y_pred)
    return {"accuracy": float(np.mean(t == p)), "macro_f1": _macro_f1(t, p)}


def polarity_confusion(y_true: Sequence[str], y_pred: Sequence[str]) -> np.ndarray:
    """3x3 confusion matrix, rows = gold, columns = predicted, order = POLARITIES."""
    return confusion_matrix(y_true, y_pred, labels=POLARITIES)


# ------------------------------------------------------------------- statistics
def bootstrap_ci(stat: Callable[[np.ndarray], float], n: int, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI. ``stat`` receives an array of resampled indices."""
    rng = np.random.default_rng(seed)
    vals = [stat(rng.integers(0, n, n)) for _ in range(n_boot)]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_bootstrap(stat: Callable[[np.ndarray], float], stat_b: Callable[[np.ndarray], float], n: int,
                     n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """Paired bootstrap test that system A beats system B.

    Returns the observed difference and the share of resamples where A <= B
    (a one-sided p-value; below 0.05 means A is significantly better).
    """
    rng = np.random.default_rng(seed)
    full = np.arange(n)
    delta = stat(full) - stat_b(full)
    worse = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if stat(idx) - stat_b(idx) <= 0:
            worse += 1
    return {"delta": float(delta), "p_value": worse / n_boot}


def macro_f1_stat(y_true: Sequence[str], y_pred: Sequence[str],
                  groups: Sequence[str] | None = None) -> Callable[[np.ndarray], float]:
    """Build a bootstrap statistic computing macro-F1.

    Without ``groups`` the bootstrap resamples aspects. With ``groups`` (the sentence id of
    each aspect) it resamples whole sentences: aspects of one sentence share context and
    are not independent, so resampling them one by one would make the intervals too narrow.
    Pass ``n_units(groups)`` as ``n`` to ``bootstrap_ci`` / ``paired_bootstrap`` in that case.
    """
    t, p = _encode(y_true), _encode(y_pred)
    if groups is None:
        return lambda idx: _macro_f1(t[idx], p[idx])
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]

    def stat(idx: np.ndarray) -> float:
        sel = np.concatenate([members[i] for i in idx])
        return _macro_f1(t[sel], p[sel])

    return stat


def n_units(groups: Sequence[str]) -> int:
    """Number of distinct sentences, the resampling unit of a grouped bootstrap."""
    return len(set(groups))


def span_f1_stat(gold: Sequence[Sequence], pred: Sequence[Sequence]) -> Callable[[np.ndarray], float]:
    """Build a bootstrap statistic computing span F1 on resampled sentences."""
    counts = span_counts(gold, pred)
    return lambda idx: prf_from_counts(counts[idx])["f1"]
