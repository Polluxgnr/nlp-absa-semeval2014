"""Transformer models for ABSA, built on any Hugging Face encoder.

* ``TokenTagger``      aspect term extraction as BIO token classification.
* ``AspectClassifier`` polarity of one aspect. Input modes (ablations):
      - ``pair``      [CLS] sentence [SEP] aspect [SEP]           (default)
      - ``marker``    the aspect wrapped in "<t> ... </t>" inside the sentence
      - ``sentence``  sentence only: the model is NOT told which aspect (aspect-blind ablation)
  Pooling: ``cls`` (first token) or ``span`` (mean of the aspect's sub-tokens in the sentence).
  Also used for aspect *category* sentiment (implicit aspects), with the category name as
  the second segment and an extra "none" class.
* ``JointABSA``        one shared encoder, two heads: BIO tagging + span-pooled polarity,
                       trained with a weighted sum of both losses (multi-task learning).

Encoding helpers turn raw (sentence, span) examples into tensors and keep the
character offsets needed to map sub-tokens back to aspect spans.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from models.crf import CRF, pack
from models.utils import BIO2ID, Span

# Inline aspect markers for the "marker" ablation. Plain characters on purpose: new special
# tokens would need resized, randomly initialised embeddings, which hurts a small dataset.
MARK_L, MARK_R = "<t> ", " </t>"


# ============================================================================ encoding
@dataclass
class Encoded:
    """A batch ready for the models (all tensors share the batch dimension)."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    span_mask: torch.Tensor | None = None     # (B, T) 1 on the aspect's sub-tokens
    labels: torch.Tensor | None = None        # (B,) polarity ids or (B, T) BIO ids
    offsets: list[list[tuple[int, int]]] | None = None  # per token char offsets in the sentence


def _token_span_mask(offsets, seq_ids, span: Span) -> list[int]:
    """1 for sub-tokens of segment 0 overlapping the character span."""
    s, e = span
    return [int(sid == 0 and os < e and oe > s and oe > os) for (os, oe), sid in zip(offsets, seq_ids)]


def encode_aspects(tokenizer, examples: Sequence[tuple[str, Span]], labels: Sequence[int] | None = None,
                   mode: str = "pair", max_len: int = 128, second: Sequence[str] | None = None) -> Encoded:
    """Encode (sentence, aspect span) examples for ``AspectClassifier``.

    ``second`` overrides the text of the second segment (used for category names).
    """
    # Why a sentence pair: one sentence often holds aspects with opposite opinions
    # ("great battery, dim screen"). Putting the aspect in the second segment lets the
    # encoder's attention condition every token on the aspect being judged (Sun et al., 2019).
    firsts, seconds, spans = [], [], []
    for i, (text, (s, e)) in enumerate(examples):
        if mode == "marker":
            firsts.append(text[:s] + MARK_L + text[s:e] + MARK_R + text[e:])
            spans.append((s, e + len(MARK_L) + len(MARK_R)))
            seconds.append(None)
        else:
            firsts.append(text)
            spans.append((s, e))
            seconds.append(None if mode == "sentence" else (second[i] if second else text[s:e]))
    kwargs = dict(truncation=True, max_length=max_len, padding=True, return_offsets_mapping=True,
                  return_tensors="pt")
    if all(x is None for x in seconds):
        enc = tokenizer(firsts, **kwargs)
    else:
        enc = tokenizer(firsts, [x or "" for x in seconds], **kwargs)
    # The offset mapping gives each sub-token's character range, which is how a character
    # span from the dataset is located among sub-tokens without re-tokenising by hand.
    masks = [_token_span_mask(enc["offset_mapping"][b].tolist(), enc.sequence_ids(b), spans[b])
             for b in range(len(firsts))]
    return Encoded(enc["input_ids"], enc["attention_mask"], torch.tensor(masks, dtype=torch.float),
                   torch.tensor(labels) if labels is not None else None)


def encode_tagging(tokenizer, texts: Sequence[str], spans: Sequence[Sequence[Span]] | None = None,
                   max_len: int = 128) -> Encoded:
    """Encode sentences for BIO tagging. Special and padding tokens get label -100."""
    enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding=True,
                    return_offsets_mapping=True, return_tensors="pt")
    offsets = [[tuple(o) for o in enc["offset_mapping"][b].tolist()] for b in range(len(texts))]
    labels = None
    if spans is not None:
        labels = []
        for b, sp in enumerate(spans):
            seq_ids = enc.sequence_ids(b)
            row = []
            for (os, oe), sid in zip(offsets[b], seq_ids):
                if sid is None or oe <= os:
                    row.append(-100)  # [CLS]/[SEP]/padding: ignored by the loss (ignore_index)
                    continue
                tag = "O"
                for s, e in sp:
                    if os < e and oe > s:
                        # First sub-token of the term = B; later sub-tokens and words = I.
                        # Labelling every sub-token (not only the first) gives more training signal.
                        tag = "B" if os <= s else "I"
                        break
                row.append(BIO2ID[tag])
            labels.append(row)
        labels = torch.tensor(labels)
    return Encoded(enc["input_ids"], enc["attention_mask"], labels=labels, offsets=offsets)


def decode_tags(text: str, offsets: Sequence[tuple[int, int]], tag_ids: Sequence[int]) -> list[Span]:
    """Turn sub-token BIO predictions into character spans, snapped to whole words."""
    spans: list[list[int]] = []
    for (os, oe), t in zip(offsets, tag_ids):
        if oe <= os:
            continue
        if t == BIO2ID["B"] and not (spans and spans[-1][1] == os):  # word-piece continuation stays in span
            spans.append([os, oe])
        elif t in (BIO2ID["B"], BIO2ID["I"]):
            if spans and os - spans[-1][1] <= 1:
                spans[-1][1] = oe
            else:
                spans.append([os, oe])
    # Gold spans are whole words, so a prediction cut inside a word ("touch" of "touchpad")
    # would always be scored wrong; snapping to word boundaries fixes the encoding, not the model.
    out = []
    for s, e in spans:
        while s > 0 and text[s - 1].isalnum():
            s -= 1
        while e < len(text) and text[e].isalnum():
            e += 1
        out.append((s, e))
    return out


# ============================================================================== models
class _EncoderBase(nn.Module):
    """Loads a pretrained encoder and optionally freezes it (ablation)."""

    def __init__(self, model_name: str, freeze_encoder: bool = False, dropout: float = 0.1,
                 encoder: nn.Module | None = None) -> None:
        super().__init__()
        self.encoder = encoder if encoder is not None else AutoModel.from_pretrained(model_name)
        self.hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        if freeze_encoder:  # ablation: how much comes from fine-tuning vs. pretrained features
            for p in self.encoder.parameters():
                p.requires_grad = False

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def span_pool(hidden: torch.Tensor, span_mask: torch.Tensor) -> torch.Tensor:
    """Mean of the hidden states under ``span_mask``; falls back to the first token.

    Mean (not first sub-token) so multi-word aspects like "battery life" use every word,
    and the result does not depend on how the tokenizer splits the term.
    """
    denom = span_mask.sum(1, keepdim=True)
    pooled = (hidden * span_mask.unsqueeze(-1)).sum(1) / denom.clamp(min=1)
    return torch.where(denom > 0, pooled, hidden[:, 0])


class AspectClassifier(_EncoderBase):
    """Polarity of a given aspect (or category). ``pooling`` is "cls" or "span"."""

    def __init__(self, model_name: str, num_labels: int = 3, pooling: str = "cls", **kw) -> None:
        super().__init__(model_name, **kw)
        self.pooling = pooling
        self.head = nn.Linear(self.hidden, num_labels)

    def forward(self, batch: Encoded) -> torch.Tensor:
        """Polarity logits for each (sentence, aspect) example, from the pooled vector."""
        h = self.encode(batch.input_ids, batch.attention_mask)
        if self.pooling == "span" and batch.span_mask is not None:
            rep = span_pool(h, batch.span_mask)
        else:
            rep = h[:, 0]
        return self.head(self.dropout(rep))


def text_token_mask(batch: Encoded) -> torch.Tensor:
    """(B, T) 1 on sub-tokens that cover sentence characters (not [CLS], [SEP] or padding)."""
    rows = [[int(oe > os) for os, oe in row] for row in batch.offsets or []]
    return torch.tensor(rows, dtype=torch.long, device=batch.input_ids.device)


class TokenTagger(_EncoderBase):
    """BIO tagger for aspect term extraction, with an optional CRF output layer.

    Without CRF each sub-token's tag is the argmax of its own logits. With ``use_crf`` the
    logits become emission scores of a linear-chain CRF (see models/crf.py), trained with
    the sequence log-likelihood and decoded with Viterbi.
    """

    def __init__(self, model_name: str, use_crf: bool = False, **kw) -> None:
        super().__init__(model_name, **kw)
        self.head = nn.Linear(self.hidden, len(BIO2ID))
        self.crf = CRF(len(BIO2ID)) if use_crf else None

    def forward(self, batch: Encoded) -> torch.Tensor:
        """Per-sub-token B/I/O logits."""
        return self.head(self.dropout(self.encode(batch.input_ids, batch.attention_mask)))

    def crf_loss(self, batch: Encoded) -> torch.Tensor:
        """CRF negative log-likelihood on the labelled sub-tokens."""
        assert self.crf is not None and batch.labels is not None
        mask = (batch.labels != -100).long()
        emissions, packed_mask = pack(self(batch), mask)
        tags, _ = pack(batch.labels.clamp(min=0), mask)
        return self.crf.neg_log_likelihood(emissions, tags, packed_mask)

    def predict_tags(self, batch: Encoded) -> list[list[int]]:
        """Tag ids per sub-token (O on special tokens), by Viterbi or by argmax."""
        logits = self(batch)
        if self.crf is None:
            return logits.argmax(-1).tolist()
        mask = text_token_mask(batch)
        emissions, packed_mask = pack(logits, mask)
        paths = self.crf.decode(emissions, packed_mask)
        out = []
        for b, path in enumerate(paths):  # scatter the packed path back to sub-token positions
            row = [BIO2ID["O"]] * logits.shape[1]
            for pos, tag in zip(mask[b].nonzero(as_tuple=True)[0].tolist(), path):
                row[pos] = tag
            out.append(row)
        return out


class JointABSA(_EncoderBase):
    """Shared encoder with a tagging head and a span-pooled polarity head.

    Training uses gold spans for the polarity head (teacher forcing); at inference the
    spans come from the tagging head, so one encoder pass serves both tasks.
    """

    def __init__(self, model_name: str, num_polarities: int = 3, **kw) -> None:
        super().__init__(model_name, **kw)
        self.tag_head = nn.Linear(self.hidden, len(BIO2ID))
        # A small MLP rather than a single linear layer: the pooled span vector was shaped by
        # the tagging objective too, so the polarity head gets one hidden layer to re-project it.
        self.pol_head = nn.Sequential(nn.Linear(self.hidden, self.hidden), nn.Tanh(),
                                      nn.Linear(self.hidden, num_polarities))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                span_masks: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return tag logits (B, T, 3) and, if ``span_masks`` (B, A, T) is given, polarity logits (B, A, 3)."""
        h = self.encode(input_ids, attention_mask)
        tag_logits = self.tag_head(self.dropout(h))
        if span_masks is None:
            return tag_logits, None
        # Every aspect of every sentence reuses the same encoder output: flatten (sentence, aspect)
        # pairs into one batch dimension, pool each span, then restore the (B, A) layout.
        B, A, T = span_masks.shape
        rep = span_pool(h.unsqueeze(1).expand(B, A, T, -1).reshape(B * A, T, -1), span_masks.reshape(B * A, T))
        return tag_logits, self.pol_head(self.dropout(rep)).reshape(B, A, -1)


def load_tokenizer(model_name: str):
    """Fast tokenizer (needed for offset mappings)."""
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def count_parameters(model: nn.Module) -> int:
    """Number of parameters, for the demo's model-size display."""
    return sum(p.numel() for p in model.parameters())
