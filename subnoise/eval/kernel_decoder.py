"""Evaluation through the C kernels: the Decoder's stitching, gates and scoring unchanged, the model step in C.

- window kernel (engine/kernel, libdcwn): e04's own blob (kernel:<blob>) or any model of e04's shape (d64, window
  normalisation, GroupNorm front end: subnoise.export_blob's contract);
- streaming kernel (engine/kernel/stream, libdcws): stream-ready conformers, each tile run as one stream (equal to a
  PyTorch pass over that tile), so the windowed evaluation's numbers stay comparable.
Anything else (d128 windowed, TCN, GRU) raises: no silent fallback. 10-50x faster than the PyTorch path on a CPU.
onepass=True (stream kernel only): each over as ONE stream through libdcws and libdcwt (subnoise.stream_text), the
whole live decoder in C: the same text as Decoder(stream=True) up to the kernel's float rounding.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

from .decoder import Decoder
from .stitch import StitchCfg


class KernelDecoder(Decoder):
    def __init__(self, model=None, blob: str | None = None, stitch=None, kind: str | None = None,
                 onepass: bool = False, int8: bool = False, attn8: bool = False, beam: int = 0,
                 grammar: str | None = None):
        """model: a NarrowConformer (exported to a temporary blob), or blob: a window-kernel blob (e04's).
        int8 / attn8 (streaming kernel): int8 matrix layers (dcws_set_int8) / int8 attention (dcws_set_attn8);
        int8 with a window-kernel blob: its matrix layers in int8 (dcwn_set_int8)."""
        self.stitch = stitch if stitch is not None else StitchCfg()
        self.fps = 3200 / 48
        self.batch = 1
        self.stream = False
        self.device = "cpu"
        self.repr = "mag"
        self._tmp = None
        if blob is not None:
            from ..kernel import FusedKernel
            self.kind, self.norm, self.model = "window", "window", None
            self.k = FusedKernel(blob)
            if attn8:
                raise ValueError("attn8: the window kernel has no int8 attention yet")
            if int8:
                self.k.set_int8(True)        # int8 matrix layers (DeepcwNarrowFused::set_int8)
            return
        cfg = model.cfg
        self.model = model
        self.norm = cfg.input_norm
        if kind is None:
            kind = "stream" if getattr(model, "stream_ready", False) and cfg.encoder == "conformer" else "window"
        self.kind = kind
        if onepass and kind != "stream":
            raise ValueError("onepass needs the streaming kernel (a stream-ready conformer)")
        self.onepass = onepass
        if (beam or grammar) and not onepass:
            raise ValueError("the grammar beam runs in libdcwt: onepass only")
        self.beam = beam
        self.grammar = None
        if grammar:
            from ..stream_text import Grammar
            self.grammar = Grammar(grammar)
        if (int8 or attn8) and kind != "stream":
            raise ValueError("int8 / attn8 need the streaming kernel")
        fd, self._tmp = tempfile.mkstemp(suffix=".blob")
        os.close(fd)
        if kind == "stream":
            from ..export_stream import export
            from ..kernel_stream import StreamKernel
            export(model.eval(), self._tmp)
            self.k = StreamKernel(self._tmp)
            if int8:
                self.k.set_int8(True)
            if attn8:
                self.k.set_attn8(True)
        else:
            from ..export_blob import blob_tensors, write_blob
            from ..kernel import FusedKernel
            write_blob(self._tmp, blob_tensors(model.eval()), "subnoise-eval")   # raises outside e04's contract
            self.k = FusedKernel(self._tmp)

    def __del__(self):
        if getattr(self, "_tmp", None) and os.path.exists(self._tmp):
            os.unlink(self._tmp)

    def decode_many(self, mags, fixed_p=None):
        if not getattr(self, "onepass", False):
            return super().decode_many(mags, fixed_p)
        from ..streaming import stream_features
        from ..stream_text import CStreamText
        from .decoder import TileMaker
        c = self.stitch
        if c.key_gate > 0 or c.char_gate > 0:
            raise ValueError("libdcwt implements the word gap rules and the word gate only")
        if c.needs_key and not self.k.has_key:   # as _run: no invented key-down output
            raise ValueError("this model has no key-state head: the silence rule needs one")
        kw = dict(gap_rule=c.gap_rule, word_gap_s=c.word_gap_s, silence_s=c.silence_s, word_gate=c.word_gate,
                  word_gate_ctx_s=c.word_gate_ctx_s, space_bias=c.space_bias, blank_bias=c.blank_bias)
        out = []
        for m, fp in zip(mags, fixed_p or [None] * len(mags)):
            f = stream_features(m, TileMaker(m, "running").running, self.fps, fixed_p=fp)      # [2, T, 3]
            lp, kl = self.k.run(np.ascontiguousarray(f.transpose(1, 0, 2)), block=64)
            st = CStreamText(beam=self.beam, grammar=self.grammar, **kw) if self.beam else CStreamText(**kw)
            out.append(st.push(lp, kl) + st.flush())
        return out

    def decode_timed(self, mag, fixed_p=None, step_s: float = 3.0):
        if getattr(self, "onepass", False):   # the whole over's text as ONE commit at its end (libdcwt decides
            # words as the stream goes; their commit times are not reported here): right for CER, not for latency
            t = self.decode_many([mag], [fixed_p])[0]
            return [(mag.shape[0] / self.fps, t)] if t else []
        return super().decode_timed(mag, fixed_p, step_s)

    def _run(self, tiles, with_key: bool = False):
        if with_key and not self.k.has_key:      # the PyTorch path raises too (no aux heads): no invented keys
            raise ValueError("this model / blob has no key-state head: the stitch configuration needs one")
        out = []
        for t in tiles:
            if self.kind == "window":
                lp, kp = self.k(np.asarray(t, np.float32), with_key=True)
            else:
                lp, kl = self.k.run(np.ascontiguousarray(np.asarray(t, np.float32).transpose(1, 0, 2)), block=64)
                kp = 1.0 / (1.0 + np.exp(-kl))
            out.append((lp, kp) if with_key else lp)
        return out
