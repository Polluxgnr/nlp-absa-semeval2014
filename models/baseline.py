"""Non-neural baselines for aspect term extraction (ATE) and polarity classification (ATSC).

ATE
  * ``LexiconTagger``: remembers training aspect terms and tags their longest matches,
    keeping only terms that are annotated as aspects often enough when they appear.
  * ``FeatureTagger``: per-token logistic regression on hand-crafted window features
    (a CRF-like tagger without the sequence layer).

ATSC
  * ``MajorityClassifier``: always predicts the most frequent training polarity.
  * ``VaderWindowClassifier``: rule-based VADER compound score on the words around the aspect.
  * ``TfidfAspectClassifier``: TF-IDF of the sentence and of the aspect context window,
    concatenated, then logistic regression.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from models.utils import Span, bio_to_spans, context_window, spans_to_bio, tokenize_with_offsets

AspectExample = tuple[str, Span]  # (sentence, aspect character span)


# =============================================================================== ATE
class LexiconTagger:
    """Dictionary matcher learned from the training aspect terms.

    Args:
        min_ratio: keep a term only if, among its training occurrences, at least this
            share is annotated as an aspect ("screen" yes, "it" no).
        max_len: longest term, in tokens, that is tried.
    """

    def __init__(self, min_ratio: float = 0.3, max_len: int = 6) -> None:
        self.min_ratio = min_ratio
        self.max_len = max_len
        self.lexicon: set[tuple[str, ...]] = set()

    def fit(self, texts: Sequence[str], spans: Sequence[Sequence[Span]]) -> LexiconTagger:
        """Collect aspect terms and filter them by how often they are real aspects."""
        as_aspect: Counter = Counter()
        for text, sp in zip(texts, spans):
            for s, e in sp:
                key = tuple(t.lower() for t, _, _ in tokenize_with_offsets(text[s:e]))
                if key:
                    as_aspect[key] += 1
        seen: Counter = Counter()
        for text in texts:
            words = [t.lower() for t, _, _ in tokenize_with_offsets(text)]
            for n in range(1, self.max_len + 1):
                for i in range(len(words) - n + 1):
                    key = tuple(words[i:i + n])
                    if key in as_aspect:
                        seen[key] += 1
        self.lexicon = {k for k, c in as_aspect.items() if c / max(seen[k], 1) >= self.min_ratio}
        return self

    def predict_one(self, text: str) -> list[Span]:
        """Greedy left-to-right longest match."""
        toks = tokenize_with_offsets(text)
        words = [t.lower() for t, _, _ in toks]
        spans, i = [], 0
        while i < len(words):
            for n in range(min(self.max_len, len(words) - i), 0, -1):
                if tuple(words[i:i + n]) in self.lexicon:
                    spans.append((toks[i][1], toks[i + n - 1][2]))
                    i += n
                    break
            else:
                i += 1
        return spans

    def predict(self, texts: Sequence[str]) -> list[list[Span]]:
        """Spans for each text."""
        return [self.predict_one(t) for t in texts]


def _token_features(words: list[str], i: int) -> dict[str, float | str]:
    """Window features for token ``i`` (identity, shape, affixes, neighbours)."""
    w = words[i]
    feats: dict[str, float | str] = {
        "w": w.lower(), "suf3": w[-3:].lower(), "pre3": w[:3].lower(),
        "title": float(w.istitle()), "upper": float(w.isupper()), "digit": float(w.isdigit()),
        "punct": float(not w[0].isalnum()), "len": min(len(w), 12) / 12,
    }
    for d in (-2, -1, 1, 2):
        j = i + d
        feats[f"w{d:+d}"] = words[j].lower() if 0 <= j < len(words) else "<pad>"
    feats["bigram-1"] = f"{feats['w-1']}|{w.lower()}"
    feats["bigram+1"] = f"{w.lower()}|{feats['w+1']}"
    return feats


class FeatureTagger:
    """Token-level BIO logistic regression over window features."""

    def __init__(self, C: float = 1.0) -> None:
        self.vec = DictVectorizer()
        self.clf = LogisticRegression(C=C, max_iter=2000)

    def fit(self, texts: Sequence[str], spans: Sequence[Sequence[Span]]) -> FeatureTagger:
        """Train the token classifier on BIO labels built from the gold spans."""
        X, y = [], []
        for text, sp in zip(texts, spans):
            toks = tokenize_with_offsets(text)
            words = [t for t, _, _ in toks]
            X += [_token_features(words, i) for i in range(len(words))]
            y += spans_to_bio(toks, sp)
        self.clf.fit(self.vec.fit_transform(X), y)
        return self

    def predict(self, texts: Sequence[str]) -> list[list[Span]]:
        """Tag every token, then merge B/I runs into character spans."""
        out = []
        for text in texts:
            toks = tokenize_with_offsets(text)
            if not toks:
                out.append([])
                continue
            words = [t for t, _, _ in toks]
            tags = self.clf.predict(self.vec.transform([_token_features(words, i) for i in range(len(words))]))
            out.append(bio_to_spans(toks, list(tags)))
        return out


# ============================================================================== ATSC
class MajorityClassifier:
    """Predicts the most frequent training label."""

    def fit(self, X: Sequence[AspectExample], y: Sequence[str]) -> MajorityClassifier:
        """Remember the most frequent training label."""
        self.label = Counter(y).most_common(1)[0][0]
        return self

    def predict(self, X: Sequence[AspectExample]) -> list[str]:
        """Predict the majority label for every example."""
        return [self.label] * len(X)


class VaderWindowClassifier:
    """VADER compound score on the aspect's context window, thresholded."""

    def __init__(self, width: int = 5, threshold: float = 0.05) -> None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        self.sia = SentimentIntensityAnalyzer()
        self.width, self.threshold = width, threshold

    def fit(self, X: Sequence[AspectExample], y: Sequence[str]) -> VaderWindowClassifier:
        """Nothing to learn: VADER is a fixed lexicon with rules."""
        return self  # rule-based, nothing to learn

    def score(self, text: str, span: Span) -> float:
        """VADER compound score of the words around the aspect."""
        return self.sia.polarity_scores(context_window(text, span, self.width))["compound"]

    def predict(self, X: Sequence[AspectExample]) -> list[str]:
        """Threshold the window score into negative / neutral / positive."""
        out = []
        for text, span in X:
            c = self.score(text, span)
            out.append("positive" if c >= self.threshold else "negative" if c <= -self.threshold else "neutral")
        return out


class TfidfAspectClassifier:
    """Logistic regression on [TF-IDF(sentence) ; TF-IDF(aspect window)].

    The window block is what makes it aspect-aware: two aspects of the same
    sentence share the sentence block but get different window features.
    """

    def __init__(self, width: int = 4, C: float = 2.0, use_sentence: bool = True) -> None:
        self.width, self.use_sentence = width, use_sentence
        self.sent_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self.win_vec = TfidfVectorizer(ngram_range=(1, 3), min_df=1, sublinear_tf=True)
        self.clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")

    def _windows(self, X: Sequence[AspectExample]) -> list[str]:
        return [context_window(t, s, self.width) for t, s in X]

    def fit(self, X: Sequence[AspectExample], y: Sequence[str]) -> TfidfAspectClassifier:
        """Fit both TF-IDF vocabularies, then the logistic regression."""
        blocks = [self.win_vec.fit_transform(self._windows(X))]
        if self.use_sentence:
            blocks.append(self.sent_vec.fit_transform([t for t, _ in X]))
        self.clf.fit(hstack(blocks).tocsr(), y)
        return self

    def _features(self, X: Sequence[AspectExample]):
        blocks = [self.win_vec.transform(self._windows(X))]
        if self.use_sentence:
            blocks.append(self.sent_vec.transform([t for t, _ in X]))
        return hstack(blocks).tocsr()

    def predict(self, X: Sequence[AspectExample]) -> list[str]:
        """Most probable polarity per example."""
        return list(self.clf.predict(self._features(X)))

    def predict_proba(self, X: Sequence[AspectExample]) -> np.ndarray:
        """Class probabilities, columns in ``self.clf.classes_`` order."""
        return self.clf.predict_proba(self._features(X))
