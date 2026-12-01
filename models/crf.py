"""Linear-chain conditional random field (CRF) on top of a token tagger.

Why a CRF for aspect extraction: a plain softmax tagger chooses each tag independently, so it
can output impossible or unlikely sequences (an ``I`` after an ``O``, a span cut in the middle
of "battery life"). The CRF learns a score for every tag-to-tag transition and decodes the
best *whole sequence* with the Viterbi algorithm. 42% of the transformer tagger's errors were
boundary errors, which is exactly what transition scores address.

Implemented from scratch (forward algorithm + Viterbi), following Lafferty et al. (2001)
and Lample et al. (2016). Sequences are left-aligned: ``mask`` is 1 on the real tokens,
which must come first in each row.
"""

from __future__ import annotations

import torch
from torch import nn


class CRF(nn.Module):
    """CRF over ``num_tags`` labels with learned start, end and transition scores."""

    def __init__(self, num_tags: int) -> None:
        super().__init__()
        self.num_tags = num_tags
        # transitions[i, j] = score of moving from tag i to tag j
        self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))
        self.start = nn.Parameter(torch.zeros(num_tags))
        self.end = nn.Parameter(torch.zeros(num_tags))
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def _score(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Score of the gold path: start + emissions + transitions + end. Shape (B,)."""
        L = emissions.shape[1]
        maskf = mask.float()
        score = self.start[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, L):
            step = self.transitions[tags[:, t - 1], tags[:, t]] + emissions[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            score = score + step * maskf[:, t]
        last = tags.gather(1, (mask.sum(1, keepdim=True) - 1).clamp(min=0)).squeeze(1)
        return score + self.end[last]

    def _log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """log Σ over all tag paths of exp(score), by the forward algorithm. Shape (B,)."""
        alpha = self.start + emissions[:, 0]  # (B, K)
        for t in range(1, emissions.shape[1]):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + self.transitions + emissions[:, t].unsqueeze(1), dim=1)
            alpha = torch.where(mask[:, t:t + 1].bool(), nxt, alpha)  # padded steps keep the old value
        return torch.logsumexp(alpha + self.end, dim=1)

    def neg_log_likelihood(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean negative log-likelihood of the gold tags: the training loss."""
        return (self._log_partition(emissions, mask) - self._score(emissions, tags, mask)).mean()

    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        """Viterbi: the highest-scoring tag sequence for each row (length = its mask sum)."""
        B, L, K = emissions.shape
        score = self.start + emissions[:, 0]
        back = []
        for t in range(1, L):
            total = score.unsqueeze(2) + self.transitions  # (B, K_prev, K)
            best, idx = total.max(dim=1)
            nxt = best + emissions[:, t]
            keep = mask[:, t:t + 1].bool()
            score = torch.where(keep, nxt, score)
            back.append(torch.where(keep, idx, torch.arange(K, device=idx.device).expand(B, K)))
        score = score + self.end
        paths = []
        lengths = mask.sum(1).tolist()
        for b in range(B):
            tag = int(score[b].argmax())
            path = [tag]
            for t in range(int(lengths[b]) - 1, 0, -1):
                tag = int(back[t - 1][b, tag])
                path.append(tag)
            paths.append(path[::-1])
        return paths


def pack(values: torch.Tensor, mask: torch.Tensor, fill: int | float = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Move the masked positions of each row to the front (left-aligned), as the CRF expects.

    ``values`` is (B, T) or (B, T, K); ``mask`` (B, T). Returns the packed values and mask.
    Needed because special tokens ([CLS]) sit before the words and padding after them.
    """
    B = mask.shape[0]
    lengths = mask.sum(1)
    L = max(int(lengths.max()), 1)
    out = values.new_full((B, L, *values.shape[2:]), fill)
    new_mask = torch.zeros(B, L, dtype=torch.long, device=mask.device)
    for b in range(B):
        idx = mask[b].bool().nonzero(as_tuple=True)[0]
        out[b, :len(idx)] = values[b, idx]
        new_mask[b, :len(idx)] = 1
    return out, new_mask
