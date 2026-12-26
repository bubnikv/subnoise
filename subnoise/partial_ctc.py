"""Partial CTC: a window labelled only by a fragment (M3: an RBN / CW Skimmer callsign) at an unknown position.

Target graph: [*] fragment [*], where * is a wildcard segment of any length (also zero) whose frames are not scored
(emission log-score `wild_penalty` per frame, 0 = free; a negative value discourages long wildcards, as Star
Temporal Classification's penalty). The fragment is aligned as in ordinary CTC between its characters; its first
and last frames are characters (edge_blanks=False, the default), so every frame outside it is covered by a wildcard
in exactly one way. loss = -log sum over the fragment's start/end and the alignments within it.

edge_blanks=True is the first version (blanks also before and after the fragment, as a plain CTC over frames
a..b): a frame next to the fragment is then counted twice, as a free wildcard and as an edge blank weighted by
P(blank), and the sum rewards blank posteriors everywhere outside the fragment. q7_m1a_calls (2026-12-25) was
trained so and learned to output only the call (cw-morse1 calls 94.3 -> 83.3 %); kept for reproduction.

Equivalently -log sum_{a<=b} P(fragment on frames a..b, starting and ending with a character) *
exp(wild_penalty * (T - (b - a + 1))) (with edge blanks: P_ctc(fragment | frames a..b)); the brute force is in
tests/test_partial_ctc.py. Vectorised over the batch, a Python loop over frames (401 per window).
"""
from __future__ import annotations

import torch

from .config import BLANK_INDEX

NEG = -1e30


def partial_ctc_loss(log_probs: torch.Tensor, targets: list[list[int]], wild_penalty: float = 0.0,
                     reduction: str = "mean", edge_blanks: bool = False) -> torch.Tensor:
    """log_probs [B, T, C] (log-softmax); targets: per item the fragment's class indices (non-empty).
    Returns the per-item loss (reduction "none"), or its mean / sum."""
    B, T, C = log_probs.shape
    dev = log_probs.device
    L = max(len(t) for t in targets)
    e = 1 if edge_blanks else 0                      # extended fragment: [blank] c1 blank c2 ... cn [blank]
    S = 2 * L - 1 + 2 * e
    ext = torch.full((B, S), BLANK_INDEX, dtype=torch.long, device=dev)
    lens = torch.tensor([len(t) for t in targets], device=dev)
    for b, t in enumerate(targets):
        ext[b, e:e + 2 * len(t) - 1:2] = torch.tensor(t, device=dev)
    s_idx = torch.arange(S, device=dev)
    valid = s_idx[None, :] < (2 * lens[:, None] - 1 + 2 * e)          # [B, S]
    # skip transition s-2 -> s allowed for a character differing from the one two back
    skip = torch.zeros(B, S, dtype=torch.bool, device=dev)
    skip[:, 2:] = (ext[:, 2:] != BLANK_INDEX) & (ext[:, 2:] != ext[:, :-2])
    last = 2 * lens - 2 + 2 * e                                       # last state (blank with edges, else cn)
    neg = torch.full((B, 1), NEG, device=dev, dtype=log_probs.dtype)
    emit = torch.gather(log_probs, 2, ext[:, None, :].expand(B, T, S))  # [B, T, S]
    wp = torch.tensor(wild_penalty, device=dev, dtype=log_probs.dtype)

    def ends(alpha):                                                  # mass in the fragment's final states
        a1 = torch.gather(alpha, 1, last[:, None])[:, 0]
        if not e:
            return a1
        a2 = torch.gather(alpha, 1, (last - 1)[:, None])[:, 0]
        return torch.logaddexp(a1, a2)

    pre = torch.zeros(B, device=dev, dtype=log_probs.dtype) + wp      # prefix wildcard covering frame 0
    alpha = torch.full((B, S), NEG, device=dev, dtype=log_probs.dtype)
    alpha[:, 0] = emit[:, 0, 0]
    if e and S > 1:
        alpha[:, 1] = emit[:, 0, 1]
    alpha = alpha.masked_fill(~valid, NEG)
    post = torch.full((B,), NEG, device=dev, dtype=log_probs.dtype)   # suffix wildcard (fragment done)
    for t in range(1, T):
        prev = alpha
        a = torch.logaddexp(prev, torch.cat([neg, prev[:, :-1]], 1))
        a = torch.where(skip, torch.logaddexp(a, torch.cat([neg, neg, prev[:, :-2]], 1)), a)
        enter = torch.full((B, S), NEG, device=dev, dtype=log_probs.dtype)   # from the prefix into s = 0 or 1
        enter[:, 0] = pre
        if e and S > 1:
            enter[:, 1] = pre
        a = torch.logaddexp(a, enter) + emit[:, t]
        alpha = a.masked_fill(~valid, NEG)
        post = torch.logaddexp(post, ends(prev)) + wp
        pre = pre + wp
    total = torch.logaddexp(post, ends(alpha))
    loss = -total
    return loss.mean() if reduction == "mean" else loss.sum() if reduction == "sum" else loss


FULL, CALL, UNLABELED = 0, 1, 2   # per-row label kinds: a complete transcription / only a fragment (a call) somewhere
                                  # in it / no text at all (distillation only: no CTC term)


def routed_ctc_loss(lp_tbc: torch.Tensor, targets: torch.Tensor, tlen: torch.Tensor, kinds: torch.Tensor | None,
                    ctc: torch.nn.CTCLoss, call_weight: float = 1.0, wild_penalty: float = 0.0,
                    edge_blanks: bool = False, call_loss: str = "contains"):
    """The trainer's CTC term over a batch whose rows carry different labels (docs: the CODEX follow-up).

    lp_tbc [T, B, C] log-probs; targets / tlen as torch CTCLoss (concatenated); kinds [B] (FULL / CALL, None: all
    FULL). FULL rows: ordinary CTC (`ctc`, mean over rows of loss / target length). CALL rows: call_loss "contains"
    (-log P(the output contains the fragment), subnoise.contains_ctc: normalised; the default) or "partial"
    ([*] fragment [*], wildcards unscored: rewards blanks around and copies of the fragment), divided by the fragment
    length so a row weighs per character like CTCLoss's mean. Combined as (n_full * L_full + call_weight * sum L_call) / (n_full + n_call).
    Returns (loss, L_full or None, mean L_call or None)."""
    T, B, _ = lp_tbc.shape
    if kinds is None or bool((kinds == FULL).all()):
        return ctc(lp_tbc, targets, torch.full((B,), T, dtype=torch.long), tlen), None, None
    parts = torch.split(targets, tlen.tolist())
    full = [i for i in range(B) if int(kinds[i]) == FULL]
    call = [i for i in range(B) if int(kinds[i]) == CALL]
    total, n = lp_tbc.new_zeros(()), 0
    l_full = l_call = None
    if full:
        tf = torch.cat([parts[i] for i in full])
        l_full = ctc(lp_tbc[:, full], tf, torch.full((len(full),), T, dtype=torch.long),
                     torch.tensor([len(parts[i]) for i in full], dtype=torch.long))
        total = total + len(full) * l_full
        n += len(full)
    frags = [parts[i].tolist() for i in call]
    keep = [k for k, f in enumerate(frags) if f]
    if keep:
        rows = [call[k] for k in keep]
        if call_loss == "contains":
            from .contains_ctc import contains_ctc_loss_fast
            lc = contains_ctc_loss_fast(lp_tbc[:, rows].transpose(0, 1), [frags[k] for k in keep], reduction="none")
        elif call_loss == "partial":
            lc = partial_ctc_loss_fast(lp_tbc[:, rows].transpose(0, 1), [frags[k] for k in keep], wild_penalty,
                                       reduction="none", edge_blanks=edge_blanks)
        else:
            raise ValueError(f"call_loss {call_loss!r}")
        lc = lc / torch.tensor([len(frags[k]) for k in keep], dtype=lc.dtype, device=lc.device)
        l_call = lc.mean()
        total = total + call_weight * lc.sum()
        n += len(keep)
    return total / max(1, n), l_full, l_call


# ---- fast path: the same loss and its analytic gradient in C (subnoise/csrc/partial_ctc.c) ----

_LIB = None


def _lib():
    """libpctc.so, built on first use (cc -O2); None when it cannot be built (the PyTorch loop is used)."""
    global _LIB
    if _LIB is not None:
        return _LIB or None
    import ctypes
    import os
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    src, out = root / "subnoise/csrc/partial_ctc.c", root / "engine/kernel/build/libpctc.so"
    try:
        if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(f".so.{os.getpid()}")
            subprocess.run(["cc", "-O2", "-fPIC", "-shared", "-fvisibility=hidden", "-o", str(tmp), str(src), "-lm"],
                           check=True, capture_output=True)
            os.replace(tmp, out)
        lib = ctypes.CDLL(str(out))
        P = ctypes.POINTER
        lib.pctc.restype = ctypes.c_int
        lib.pctc.argtypes = [P(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int, P(ctypes.c_int),
                             P(ctypes.c_int), ctypes.c_float, ctypes.c_int, ctypes.c_int, P(ctypes.c_double),
                             P(ctypes.c_float)]
        _LIB = lib
    except Exception:
        _LIB = False
    return _LIB or None


class _PartialCTC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lp, frags, wild, edge_blanks=False):
        import ctypes
        import numpy as np
        x = np.ascontiguousarray(lp.detach().float().cpu().numpy())
        B, T, C = x.shape
        flat = np.array([c for f in frags for c in f], np.int32)
        flen = np.array([len(f) for f in frags], np.int32)
        loss = np.zeros(B, np.float64)
        grad = np.zeros_like(x)
        P = ctypes.POINTER
        if _lib().pctc(x.ctypes.data_as(P(ctypes.c_float)), B, T, C, flat.ctypes.data_as(P(ctypes.c_int)),
                       flen.ctypes.data_as(P(ctypes.c_int)), float(wild), BLANK_INDEX, int(bool(edge_blanks)),
                       loss.ctypes.data_as(P(ctypes.c_double)), grad.ctypes.data_as(P(ctypes.c_float))) != 0:
            raise MemoryError("pctc")
        ctx.save_for_backward(torch.from_numpy(grad).to(lp.device, lp.dtype))
        return torch.from_numpy(loss).to(lp.device, lp.dtype)

    @staticmethod
    def backward(ctx, gout):
        (grad,) = ctx.saved_tensors
        return gout[:, None, None] * grad, None, None, None


def partial_ctc_loss_fast(log_probs: torch.Tensor, targets: list[list[int]], wild_penalty: float = 0.0,
                          reduction: str = "mean", edge_blanks: bool = False) -> torch.Tensor:
    """partial_ctc_loss computed in C with its analytic gradient (falls back to the PyTorch loop)."""
    if _lib() is None:
        return partial_ctc_loss(log_probs, targets, wild_penalty, reduction, edge_blanks)
    loss = _PartialCTC.apply(log_probs, targets, wild_penalty, edge_blanks)
    return loss.mean() if reduction == "mean" else loss.sum() if reduction == "sum" else loss
