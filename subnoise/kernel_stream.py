"""ctypes binding of libdcws.so, the streaming kernel (engine/kernel/stream/build.sh builds it)."""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parent.parent / "engine/kernel/build/libdcws.so"
_f = ctypes.POINTER(ctypes.c_float)


class StreamKernel:
    def __init__(self, blob: str, lib: str | Path = LIB):
        self.lib = L = ctypes.CDLL(str(lib))
        L.dcws_load.restype = ctypes.c_void_p
        L.dcws_load.argtypes = [ctypes.c_char_p]
        L.dcws_open.restype = ctypes.c_void_p
        L.dcws_open.argtypes = [ctypes.c_void_p]
        L.dcws_free.argtypes = L.dcws_close.argtypes = [ctypes.c_void_p]
        L.dcws_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        for fn in (L.dcws_push, L.dcws_flush):
            fn.restype = ctypes.c_long
        L.dcws_push.argtypes = [ctypes.c_void_p, _f, ctypes.c_long, _f, _f, ctypes.c_long]
        L.dcws_flush.argtypes = [ctypes.c_void_p, _f, _f, ctypes.c_long]
        self.m = L.dcws_load(str(blob).encode())
        if not self.m:
            raise ValueError(f"{blob}: not a streaming-kernel blob (v2)")
        info = (ctypes.c_int * 8)()
        L.dcws_info(self.m, info)
        self.d, self.layers, self.left, self.right, self.k, self.ncls, self.has_key, self.cap = list(info)

    def __del__(self):
        if getattr(self, "m", None):
            self.lib.dcws_free(self.m)

    def run(self, feats: np.ndarray, block: int = 16) -> tuple[np.ndarray, np.ndarray]:
        """feats [T, in_ch, n_freq] (one whole stream, pushed `block` input frames at a time) ->
        (log-probs [T', ncls], key-down logits [T'])."""
        x = np.ascontiguousarray(feats, np.float32)
        t_out = (x.shape[0] - 1) // 2 + 1
        lp = np.zeros((t_out + 8, self.ncls), np.float32)
        key = np.zeros(t_out + 8, np.float32)
        ch = self.lib.dcws_open(self.m)
        n = 0
        try:
            for a in range(0, x.shape[0], block):
                b = min(x.shape[0], a + block)
                n += self.lib.dcws_push(ch, x[a:b].ctypes.data_as(_f), b - a, lp[n:].ctypes.data_as(_f),
                                        key[n:].ctypes.data_as(_f), len(key) - n)
            n += self.lib.dcws_flush(ch, lp[n:].ctypes.data_as(_f), key[n:].ctypes.data_as(_f), len(key) - n)
        finally:
            self.lib.dcws_close(ch)
        return lp[:n], key[:n]
