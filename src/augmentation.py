"""Negation data augmentation for aspect polarity.

Why: negation is the second cause of polarity errors (22% on laptops). The model reads
"enjoy" in "Did not enjoy the new Windows 8" and answers positive. Training sets contain few
negated opinions, so we create more of them with a rule that keeps the label correct:

    "The screen is great."      (screen, positive)
 -> "The screen is not great."  (screen, negative)

Rule, kept deliberately narrow so the new label is reliable:
* the sentence has exactly ONE aspect, labelled **positive**. Negating a positive opinion
  ("not great") reliably gives a negative one, while negating a negative one ("not useless",
  "not frustrating") gives something weak or neutral, so those are not generated;
* at most 3 words after the aspect comes a copula ("is", "was", "are", "were", "looks", "seems",
  "feels", "'s"), optionally an intensifier, then an adjective with VADER valence >= 1.5, so the
  opinion is about this aspect and clearly positive;
* the copula is not already negated.
We insert "not" after the copula and label the copy negative. Sentences that do not match are skipped,
so it adds few but clean examples (39 on laptops, about 100 on restaurants) rather than many noisy ones.
"""

from __future__ import annotations

import re

COPULA = re.compile(r"\b(is|was|are|were|looks|seems|feels|'s)\s+((?:very|really|so|too|extremely)\s+)?([A-Za-z]+)\b",
                    re.I)
NEGATED = re.compile(r"\b(not|n't|never|no)\b", re.I)
MAX_GAP_WORDS = 3  # words allowed between the aspect and its verb


def _lexicon() -> dict[str, float]:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer().lexicon


def negate_example(text: str, span: tuple[int, int], label: str, lexicon: dict[str, float],
                   min_valence: float = 1.5) -> tuple[str, tuple[int, int], str] | None:
    """Return a negated copy of one (sentence, aspect, label) example, or None if the rule does not apply."""
    if label != "positive":
        return None
    m = COPULA.search(text, span[1])  # only opinions stated after the aspect
    if m is None or len(text[span[1]:m.start()].split()) > MAX_GAP_WORDS:
        return None
    if NEGATED.search(text[span[1]:m.end()]):
        return None
    valence = lexicon.get(m.group(3).lower())
    if valence is None or valence < min_valence or m.group(3).lower() == "pretty":
        return None  # "pretty" is mostly an intensifier ("pretty good"), not the opinion word
    cut = m.end(1)  # right after the copula; the aspect span is before it, so it does not move
    return text[:cut] + " not" + text[cut:], span, "negative"


def augment_negation(examples: list[tuple[str, tuple[int, int]]], labels: list[str],
                     sentence_ids: list[str]) -> tuple[list[tuple[str, tuple[int, int]]], list[str], int]:
    """Append negated copies of eligible single-aspect examples. Returns (examples, labels, n_added)."""
    counts: dict[str, int] = {}
    for sid in sentence_ids:
        counts[sid] = counts.get(sid, 0) + 1
    lexicon = _lexicon()
    new_x, new_y = list(examples), list(labels)
    for (text, span), label, sid in zip(examples, labels, sentence_ids):
        if counts[sid] != 1:  # several aspects: "not" could change another aspect's opinion
            continue
        out = negate_example(text, span, label, lexicon)
        if out is not None:
            new_x.append((out[0], out[1]))
            new_y.append(out[2])
    return new_x, new_y, len(new_x) - len(examples)
