"""Streaming decoding with a stream-ready model (NarrowConformer.stream_ready: running input level, BatchNorm
front end, no absolute position, banded attention): every output frame is a function of the stream within the
model's receptive field, so a decoder can compute each frame once and keep it (the C kernel's job, with
per-layer key/value caches).

`stream_forward` is the reference for that: it runs the model on crops of the stream, each with its receptive
field as margins, and keeps only the frames whose whole receptive field is inside the crop (or at a real
stream edge). Its output equals one forward pass over the whole stream (tests/test_streaming.py), which is
the property the reuse needs; crops keep the memory bounded for long overs.
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def stream_forward(model, x: torch.Tensor, chunk: int = 300, return_aux: bool = False):
    """x [B, C, T, F] (a whole stream) -> log-probs [B, T', classes] (and key-down logits [B, T'])."""
    past, future = model.receptive_field()
    from .model import layer_rates
    align = max(layer_rates(model.cfg)) if model.cfg.encoder == "conformer" else 1
    t_in = x.shape[2]
    t_out = (t_in - 1) // 2 + 1
    lps, keys = [], []
    for c0 in range(0, t_out, chunk):
        c1 = min(t_out, c0 + chunk)
        o0, o1 = max(0, c0 - past), min(t_out, c1 + future)        # output frames of the crop
        o0 -= o0 % align                                             # multirate blocks: pairs from frame 0
        a, b = 2 * o0, min(t_in, 2 * o1)                             # its input frames (even start: stride 2)
        r = model(x[:, :, a:b], return_aux=return_aux, edges=(a == 0, b == t_in))
        lp = r[0] if return_aux else r
        lps.append(lp[:, c0 - o0:c1 - o0])
        if return_aux:
            keys.append(r[1][:, c0 - o0:c1 - o0])
    lp = torch.cat(lps, 1)
    return (lp, torch.cat(keys, 1)) if return_aux else lp


def stream_features(mag11: np.ndarray, running, fps: float, block_s: float = 3.0, left_s: float = 1.0,
                    right_s: float = 2.0, fixed_p: int | None = None) -> np.ndarray:
    """mag11 [T, 11] -> [2, T, 3]: the line bin p re-picked every block_s from the profile over
    [block - left_s, block end + right_s] (the span of a stitcher window, so the same tiles as the stitched
    decode), each frame from slice p normalised as a stream (`running(p)` -> [2, T, 3])."""
    t = mag11.shape[0]
    prof = mag11[:, :11]                       # [T, 22] (multi-resolution): the 80 ms bins pick the line
    blk, lo_n, hi_n = (max(2, int(round(v * fps / 2)) * 2) for v in (block_s, left_s, right_s))
    out = None
    for a in range(0, t, blk):
        lo, hi = max(0, a - lo_n), min(t, a + blk + hi_n)
        p = fixed_p if fixed_p is not None else int(np.clip(np.argmax(prof[lo:hi].sum(0)), 1, 9))
        r = running(p)
        if out is None:
            out = np.empty((r.shape[0], t, 3), np.float32)
        out[:, a:a + blk] = r[:, a:a + blk]
    return out if out is not None else np.empty((2, 0, 3), np.float32)
