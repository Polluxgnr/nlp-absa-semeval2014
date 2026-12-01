"""Unit tests for preprocessing, metrics, baselines and model forward passes.

The transformer tests build a tiny random BERT and a toy vocabulary, so they run
offline in seconds.  Run:  pytest -q
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score

from models.advanced import (
    AspectClassifier,
    JointABSA,
    TokenTagger,
    decode_tags,
    encode_aspects,
    encode_tagging,
    span_pool,
)
from models.baseline import FeatureTagger, LexiconTagger, MajorityClassifier, TfidfAspectClassifier
from models.utils import BIO2ID, bio_to_spans, context_window, spans_to_bio, tokenize_with_offsets
from src.evaluation import ate_metrics, atsc_metrics, bootstrap_ci, e2e_metrics, macro_f1_stat

TEXT = "The battery life is great but the screen is dim."
GOLD = [(4, 16), (34, 40)]  # "battery life", "screen"


# ------------------------------------------------------------ preprocessing
def test_tokenize_offsets_match_text():
    for tok, s, e in tokenize_with_offsets(TEXT):
        assert TEXT[s:e] == tok


def test_bio_roundtrip():
    toks = tokenize_with_offsets(TEXT)
    tags = spans_to_bio(toks, GOLD)
    assert tags.count("B") == 2 and tags.count("I") == 1
    assert bio_to_spans(toks, tags) == GOLD


def test_bio_stray_inside_starts_span():
    toks = tokenize_with_offsets("big screen here")
    assert bio_to_spans(toks, ["O", "I", "O"]) == [(4, 10)]


def test_context_window_contains_aspect():
    win = context_window(TEXT, (34, 40), width=1)
    assert "screen" in win and "battery" not in win


# ------------------------------------------------------------------ metrics
def test_ate_metrics_exact_match():
    m = ate_metrics([GOLD], [[(4, 16), (0, 3)]])
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5


def test_e2e_requires_polarity_match():
    gold = [[(4, 16, "positive"), (34, 40, "negative")]]
    assert e2e_metrics(gold, [[(4, 16, "positive"), (34, 40, "positive")]])["f1"] == 0.5


def test_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    labels = ["negative", "neutral", "positive"]
    y, p = list(rng.choice(labels, 300)), list(rng.choice(labels, 300))
    assert atsc_metrics(y, p)["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))


def test_bootstrap_ci_brackets_point_estimate():
    y = ["positive"] * 50 + ["negative"] * 50
    p = ["positive"] * 40 + ["negative"] * 60
    lo, hi = bootstrap_ci(macro_f1_stat(y, p), len(y), n_boot=300)
    assert lo <= atsc_metrics(y, p)["macro_f1"] <= hi


# ---------------------------------------------------------------- baselines
TRAIN_TEXTS = ["The screen is great.", "Bad battery.", "I like the keyboard.", "The screen broke."]
TRAIN_SPANS = [[(4, 10)], [(4, 11)], [(11, 19)], [(4, 10)]]


def test_lexicon_tagger_finds_known_terms():
    tagger = LexiconTagger().fit(TRAIN_TEXTS, TRAIN_SPANS)
    assert tagger.predict(["Nice screen and battery."])[0] == [(5, 11), (16, 23)]


def test_feature_tagger_runs():
    tagger = FeatureTagger().fit(TRAIN_TEXTS, TRAIN_SPANS)
    out = tagger.predict(["The screen is great.", ""])
    assert len(out) == 2 and out[1] == []


def test_polarity_baselines():
    X = [(t, s[0]) for t, s in zip(TRAIN_TEXTS, TRAIN_SPANS)]
    y = ["positive", "negative", "positive", "negative"]
    assert MajorityClassifier().fit(X, y).predict(X[:2]) == ["positive", "positive"]
    clf = TfidfAspectClassifier().fit(X, y)
    assert clf.predict_proba(X).shape == (4, 2)


# --------------------------------------------------------------- transformers
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A 2-layer random BERT and a toy WordPiece tokenizer (no download)."""
    from transformers import BertConfig, BertModel

    try:
        from transformers import BertTokenizerFast as Tok
    except ImportError:  # pragma: no cover
        from transformers import BertTokenizer as Tok
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "battery", "life", "is", "great", "but",
             "screen", "dim", ".", "<", ">", "/", "t", "bat", "##tery"]
    vocab = tmp_path_factory.mktemp("tok") / "vocab.txt"
    vocab.write_text("\n".join(words), encoding="utf-8")
    tok = Tok(vocab_file=str(vocab), do_lower_case=True)
    cfg = BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64)
    return tok, lambda: BertModel(cfg)


def test_tagging_labels_align_with_spans(tiny):
    tok, _ = tiny
    enc = encode_tagging(tok, [TEXT], [GOLD])
    labels = [t for t in enc.labels[0].tolist() if t != -100]
    assert labels.count(BIO2ID["B"]) == 2


def test_decode_tags_snaps_to_words():
    text = "great battery"
    offsets = [(0, 0), (0, 5), (6, 9), (9, 13), (0, 0)]  # [CLS] great bat ##tery [SEP]
    tags = [0, BIO2ID["O"], BIO2ID["B"], BIO2ID["I"], 0]
    assert decode_tags(text, offsets, tags) == [(6, 13)]


@pytest.mark.parametrize("mode", ["pair", "marker", "sentence"])
@pytest.mark.parametrize("pooling", ["cls", "span"])
def test_aspect_classifier_forward(tiny, mode, pooling):
    tok, make = tiny
    model = AspectClassifier("tiny", pooling=pooling, encoder=make())
    enc = encode_aspects(tok, [(TEXT, GOLD[0]), (TEXT, GOLD[1])], [2, 0], mode=mode)
    logits = model(enc)
    assert logits.shape == (2, 3)
    loss = torch.nn.functional.cross_entropy(logits, enc.labels)
    loss.backward()  # gradients flow
    assert enc.span_mask.sum() > 0 or mode == "sentence"


def test_token_tagger_and_joint_forward(tiny):
    tok, make = tiny
    enc = encode_tagging(tok, [TEXT, "the screen"], [GOLD, [(4, 10)]])
    assert TokenTagger("tiny", encoder=make())(enc).shape[-1] == 3
    joint = JointABSA("tiny", encoder=make())
    masks = torch.zeros(2, 2, enc.input_ids.shape[1])
    masks[0, 0, 2] = masks[0, 1, 6] = masks[1, 0, 2] = 1
    tag_logits, pol_logits = joint(enc.input_ids, enc.attention_mask, masks)
    assert tag_logits.shape[:2] == enc.input_ids.shape and pol_logits.shape == (2, 2, 3)


def test_span_pool_falls_back_to_first_token():
    h = torch.arange(12, dtype=torch.float).reshape(1, 3, 4)
    assert torch.equal(span_pool(h, torch.zeros(1, 3)), h[:, 0])
    assert torch.equal(span_pool(h, torch.tensor([[0.0, 1.0, 1.0]])), h[0, 1:].mean(0, keepdim=True))
