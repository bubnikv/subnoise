"""Distillation losses: dense (an online teacher's full posteriors) and sparse (precomputed top-k posteriors).

Per-row KL(teacher || student) at temperature tau, summed over classes and averaged over frames; train.py averages
the rows that have a teacher target and scales by tau^2. The dense form averaged over every row equals the earlier
inline loss ((t * (log t - log s)).sum(-1).mean() * tau^2).

Sparse targets (scripts/kd_posteriors.py): the teacher's k most likely classes per frame and their log-probabilities
at T = 1. The rest of the mass (1 - their sum) is spread evenly over the other classes, then the whole distribution
is tempered: at tau 2 the tail carries real weight (dropping it moved the loss by ~17 % on peaked posteriors), and
the even spread errs only within the tail.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def dense_kd_rows(s_lp: torch.Tensor, t_lp: torch.Tensor, tau: float) -> torch.Tensor:
    """s_lp, t_lp: [T, B, C] log-probabilities (or logits). Returns [B]: frame-mean KL at temperature tau."""
    s_log = F.log_softmax(s_lp / tau, dim=-1)
    t_prob = F.softmax(t_lp.float() / tau, dim=-1)
    return (t_prob * (torch.log(t_prob.clamp(min=1e-8)) - s_log)).sum(-1).mean(0)


def sparse_kd_rows(s_lp: torch.Tensor, idx: torch.Tensor, t_lpk: torch.Tensor, tau: float) -> torch.Tensor:
    """s_lp: [T, B, C] student log-probabilities of the rows; idx: [B, T, k] long class indices; t_lpk: [B, T, k]
    the teacher's log-probabilities of those classes (T = 1). The other C - k classes share the rest of the mass
    evenly. Returns [B]: frame-mean KL at temperature tau."""
    s_log = F.log_softmax(s_lp / tau, dim=-1).transpose(0, 1)                 # [B, T, C]
    C, k = s_log.shape[-1], idx.shape[-1]
    lpk = t_lpk.float()
    s_k = s_log.gather(-1, idx)
    zk = lpk / tau
    if k == C:
        t_k = F.log_softmax(zk, dim=-1)
        return (t_k.exp() * (t_k - s_k)).sum(-1).mean(1)
    rest = (1.0 - lpk.exp().sum(-1, keepdim=True)).clamp(min=1e-10)
    zt = torch.log(rest / (C - k)) / tau                                      # [B, T, 1] each tail class
    log_z = torch.logsumexp(torch.cat([zk, zt + math.log(C - k)], -1), -1, keepdim=True)
    t_k, t_t = zk - log_z, zt - log_z
    s_tail = s_log.sum(-1, keepdim=True) - s_k.sum(-1, keepdim=True)          # sum of the student's tail logs
    kl = (t_k.exp() * (t_k - s_k)).sum(-1, keepdim=True) + t_t.exp() * ((C - k) * t_t - s_tail)
    return kl.squeeze(-1).mean(1)


def topk_posteriors(lp: torch.Tensor, k: int):
    """lp: [B, T, C] log-probabilities (or logits). Returns (idx uint8 [B, T, k], log-probs float16 [B, T, k])."""
    v, i = torch.log_softmax(lp.float(), dim=-1).topk(k, dim=-1)
    return i.to(torch.uint8), v.to(torch.float16)
