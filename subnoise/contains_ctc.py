"""Contains-CTC: -log P(the CTC output string contains a fragment), for windows labelled only by a fragment (a call).

P = sum over every CTC path (one class per frame) whose collapsed string (repeats merged, blanks removed) contains
the fragment as a substring, of the path's probability. Unlike partial CTC ([*] fragment [*], summed over the
fragment's positions: subnoise/partial_ctc.py) this is a probability (<= 1): a second copy of the call or blanks
around it earn nothing, and the frames outside the fragment keep whatever the model reads there. (Partial CTC
rewarded both: a model trained with it learned to print only the call, q7_m1a_calls.)

Forward over frames with states (k, c): k = how much of the fragment the collapsed string's suffix matches (a KMP
automaton over the fragment, k = L absorbing: found), c = the class emitted on the previous frame (a repeat of a
non-blank class adds no label). Per frame, with p = the frame's posteriors and m_k = sum_c alpha[k, c]:
  blank:              alpha'[k, blank] += m_k p(blank)
  c, repeat:          alpha'[k, c]     += alpha[k, c] p(c)
  c, new label:       alpha'[delta(k, c), c] += (m_k - alpha[k, c]) p(c)
Probabilities are rescaled every frame (log scale accumulated). Autograd gives the gradient.
"""
from __future__ import annotations

import torch

from .config import BLANK_INDEX


def kmp_delta(frag: list[int], n_cls: int) -> torch.Tensor:
    """[L + 1, n_cls] next match length after appending class c to a string whose suffix matches frag[:k];
    L is absorbing."""
    L = len(frag)
    fail = [0] * (L + 1)
    k = 0
    for i in range(1, L):
        while k and frag[i] != frag[k]:
            k = fail[k]
        if frag[i] == frag[k]:
            k += 1
        fail[i + 1] = k
    d = torch.zeros(L + 1, n_cls, dtype=torch.long)
    for s in range(L + 1):
        for c in range(n_cls):
            if s == L:
                d[s, c] = L
                continue
            k = s
            while k and frag[k] != c:
                k = fail[k]
            d[s, c] = k + 1 if frag[k] == c else 0
    return d


def contains_ctc_loss(log_probs: torch.Tensor, targets: list[list[int]], reduction: str = "mean") -> torch.Tensor:
    """log_probs [B, T, C] (log-softmax); targets: per item the fragment (non-empty, no blank). Per-item loss
    -log P(contains), or its mean / sum. Items of different fragment lengths are padded to the longest (a padded
    state is never reached)."""
    B, T, C = log_probs.shape
    dev, dt = log_probs.device, log_probs.dtype
    L = max(len(t) for t in targets)
    K = L + 1
    # D[b, k, c, k']: one-hot of the KMP transition; a padded fragment item uses its own L as the absorbing state
    D = torch.zeros(B, K, C, K, dtype=dt, device=dev)
    final = torch.zeros(B, K, dtype=dt, device=dev)
    for b, f in enumerate(targets):
        d = kmp_delta(list(f), C)                                    # [len+1, C]
        n = len(f) + 1
        D[b, torch.arange(n)[:, None], torch.arange(C)[None, :], d] = 1.0
        final[b, len(f)] = 1.0
    blank = torch.zeros(C, dtype=dt, device=dev)
    blank[BLANK_INDEX] = 1.0
    nb = 1.0 - blank
    p = log_probs.exp()
    # frame 0: from the empty string, state 0, "previous class" = blank (any first label is new)
    alpha = torch.einsum("bc,bcj->bjc", p[:, 0], D[:, 0]) * nb + (p[:, 0] * blank)[:, None, :] * \
        torch.nn.functional.one_hot(torch.zeros(B, dtype=torch.long, device=dev), K).to(dt)[:, :, None]
    logscale = torch.zeros(B, dtype=dt, device=dev)
    for t in range(1, T):
        s = alpha.sum((1, 2), keepdim=True)
        alpha = alpha / s
        logscale = logscale + s.view(B).log()
        pt = p[:, t]                                                 # [B, C]
        m = alpha.sum(2)                                             # [B, K]
        new_lab = (m[:, :, None] - alpha) * pt[:, None, :] * nb      # [B, K, C]: label c appended from state k
        moved = torch.einsum("bkc,bkcj->bjc", new_lab, D)            # to state delta(k, c), previous class c
        rep = alpha * pt[:, None, :] * nb                            # repeat: same state, same class
        blk = m[:, :, None] * (pt * blank)[:, None, :]               # blank: same state, previous class blank
        alpha = moved + rep + blk
    found = (alpha.sum(2) * final).sum(1)
    loss = -(found.clamp_min(1e-300).log() + logscale)
    return loss.mean() if reduction == "mean" else loss.sum() if reduction == "sum" else loss


# ---- fast path: the same loss and its analytic gradient in C (subnoise/csrc/contains_ctc.c) ----

_LIB = None


def _lib():
    """libcctc.so, built on first use (cc -O2); None when it cannot be built (the PyTorch version is used)."""
    global _LIB
    if _LIB is not None:
        return _LIB or None
    import ctypes
    import os
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    src, out = root / "subnoise/csrc/contains_ctc.c", root / "engine/kernel/build/libcctc.so"
    try:
        if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(f".so.{os.getpid()}")
            subprocess.run(["cc", "-O2", "-fPIC", "-shared", "-fvisibility=hidden", "-o", str(tmp), str(src), "-lm"],
                           check=True, capture_output=True)
            os.replace(tmp, out)
        lib = ctypes.CDLL(str(out))
        P = ctypes.POINTER
        lib.cctc.restype = ctypes.c_int
        lib.cctc.argtypes = [P(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int, P(ctypes.c_int),
                             P(ctypes.c_int), ctypes.c_int, P(ctypes.c_double), P(ctypes.c_float)]
        _LIB = lib
    except Exception:
        _LIB = False
    return _LIB or None


class _ContainsCTC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lp, frags):
        import ctypes
        import numpy as np
        x = np.ascontiguousarray(lp.detach().float().cpu().numpy())
        B, T, C = x.shape
        flat = np.array([c for f in frags for c in f], np.int32)
        flen = np.array([len(f) for f in frags], np.int32)
        loss = np.zeros(B, np.float64)
        grad = np.zeros_like(x)
        P = ctypes.POINTER
        if _lib().cctc(x.ctypes.data_as(P(ctypes.c_float)), B, T, C, flat.ctypes.data_as(P(ctypes.c_int)),
                       flen.ctypes.data_as(P(ctypes.c_int)), BLANK_INDEX, loss.ctypes.data_as(P(ctypes.c_double)),
                       grad.ctypes.data_as(P(ctypes.c_float))) != 0:
            raise MemoryError("cctc")
        ctx.save_for_backward(torch.from_numpy(grad).to(lp.device, lp.dtype))
        return torch.from_numpy(loss).to(lp.device, lp.dtype)

    @staticmethod
    def backward(ctx, gout):
        (grad,) = ctx.saved_tensors
        return gout[:, None, None] * grad, None


def contains_ctc_loss_fast(log_probs: torch.Tensor, targets: list[list[int]], reduction: str = "mean") -> torch.Tensor:
    """contains_ctc_loss computed in C with its analytic gradient (falls back to the PyTorch version)."""
    if _lib() is None:
        return contains_ctc_loss(log_probs, targets, reduction)
    loss = _ContainsCTC.apply(log_probs, targets)
    return loss.mean() if reduction == "mean" else loss.sum() if reduction == "sum" else loss
