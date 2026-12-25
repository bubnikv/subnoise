"""Evaluation through the C kernels: the Decoder's stitching, gates and scoring unchanged, the model step in C.

- window kernel (engine/kernel, libdcwn): e04's own blob (kernel:<blob>) or any model of e04's shape (d64, window
  normalisation, GroupNorm front end: subnoise.export_blob's contract);
- streaming kernel (engine/kernel/stream, libdcws): stream-ready conformers, each tile run as one stream (equal to a
  PyTorch pass over that tile), so the windowed evaluation's numbers stay comparable.
Anything else (d128 windowed, TCN, GRU) raises: no silent fallback. 10-50x faster than the PyTorch path on a CPU.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np

from .decoder import Decoder
from .stitch import StitchCfg


class KernelDecoder(Decoder):
    def __init__(self, model=None, blob: str | None = None, stitch=None, kind: str | None = None):
        """model: a NarrowConformer (exported to a temporary blob), or blob: a window-kernel blob (e04's)."""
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
            return
        cfg = model.cfg
        self.model = model
        self.norm = cfg.input_norm
        if kind is None:
            kind = "stream" if getattr(model, "stream_ready", False) and cfg.encoder == "conformer" else "window"
        self.kind = kind
        fd, self._tmp = tempfile.mkstemp(suffix=".blob")
        os.close(fd)
        if kind == "stream":
            from ..export_stream import export
            from ..kernel_stream import StreamKernel
            export(model.eval(), self._tmp)
            self.k = StreamKernel(self._tmp)
        else:
            from ..export_blob import blob_tensors, write_blob
            from ..kernel import FusedKernel
            write_blob(self._tmp, blob_tensors(model.eval()), "subnoise-eval")   # raises outside e04's contract
            self.k = FusedKernel(self._tmp)

    def __del__(self):
        if getattr(self, "_tmp", None) and os.path.exists(self._tmp):
            os.unlink(self._tmp)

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
