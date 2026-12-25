"""Partial CTC: a window labelled only by a fragment (M3: an RBN / CW Skimmer callsign) at an unknown position.

Target graph: [*] fragment [*], where * is a wildcard segment of any length (also zero) whose frames are not scored
(emission log-score `wild_penalty` per frame, 0 = free; a negative value discourages long wildcards, as Star
Temporal Classification's penalty). The fragment itself is aligned as in ordinary CTC (blanks between and around
its characters). loss = -log sum over the fragment's start/end and CTC alignments within it.

Equivalently -log sum_{a<=b} P_ctc(fragment | frames a..b) * exp(wild_penalty * (T - (b - a + 1))) (the brute force
in tests/test_partial_ctc.py). Vectorised over the batch, a Python loop over frames (401 per window).
"""
from __future__ import annotations

import torch

from .config import BLANK_INDEX

NEG = -1e30


def partial_ctc_loss(log_probs: torch.Tensor, targets: list[list[int]], wild_penalty: float = 0.0,
                     reduction: str = "mean") -> torch.Tensor:
    """log_probs [B, T, C] (log-softmax); targets: per item the fragment's class indices (non-empty).
    Returns the per-item loss (reduction "none"), or its mean / sum."""
    B, T, C = log_probs.shape
    dev = log_probs.device
    L = max(len(t) for t in targets)
    S = 2 * L + 1                                    # extended fragment: blank c1 blank c2 ... blank
    ext = torch.full((B, S), BLANK_INDEX, dtype=torch.long, device=dev)
    lens = torch.tensor([len(t) for t in targets], device=dev)
    for b, t in enumerate(targets):
        ext[b, 1:2 * len(t):2] = torch.tensor(t, device=dev)
    s_idx = torch.arange(S, device=dev)
    valid = s_idx[None, :] < (2 * lens[:, None] + 1)                  # [B, S]
    # skip transition s-2 -> s allowed for a character differing from the one two back
    skip = torch.zeros(B, S, dtype=torch.bool, device=dev)
    skip[:, 2:] = (ext[:, 2:] != BLANK_INDEX) & (ext[:, 2:] != ext[:, :-2])
    last = 2 * lens                                                   # final blank index; last char = last - 1
    neg = torch.full((B, 1), NEG, device=dev, dtype=log_probs.dtype)
    emit = torch.gather(log_probs, 2, ext[:, None, :].expand(B, T, S))  # [B, T, S]
    wp = torch.tensor(wild_penalty, device=dev, dtype=log_probs.dtype)

    def ends(alpha):                                                  # mass in the fragment's final states
        a1 = torch.gather(alpha, 1, last[:, None])[:, 0]
        a2 = torch.gather(alpha, 1, (last - 1)[:, None])[:, 0]
        return torch.logaddexp(a1, a2)

    pre = torch.zeros(B, device=dev, dtype=log_probs.dtype) + wp      # prefix wildcard covering frame 0
    alpha = torch.full((B, S), NEG, device=dev, dtype=log_probs.dtype)
    alpha[:, 0] = emit[:, 0, 0]
    alpha[:, 1] = emit[:, 0, 1]
    alpha = alpha.masked_fill(~valid, NEG)
    post = torch.full((B,), NEG, device=dev, dtype=log_probs.dtype)   # suffix wildcard (fragment done)
    for t in range(1, T):
        prev = alpha
        a = torch.logaddexp(prev, torch.cat([neg, prev[:, :-1]], 1))
        a = torch.where(skip, torch.logaddexp(a, torch.cat([neg, neg, prev[:, :-2]], 1)), a)
        enter = torch.full((B, S), NEG, device=dev, dtype=log_probs.dtype)   # from the prefix into s = 0 or 1
        enter[:, 0] = pre
        enter[:, 1] = pre
        a = torch.logaddexp(a, enter) + emit[:, t]
        alpha = a.masked_fill(~valid, NEG)
        post = torch.logaddexp(post, ends(prev)) + wp
        pre = pre + wp
    total = torch.logaddexp(post, ends(alpha))
    loss = -total
    return loss.mean() if reduction == "mean" else loss.sum() if reduction == "sum" else loss
