"""ctypes binding of the streaming kernel (engine/kernel/stream/build.sh builds it).

libdcws.so: optimised (x86-64: AVX2+FMA or SSE2 picked at load; NEON on ARM); libdcws_sse.so (x86-64): the SSE2
variant alone; libdcws_generic.so: the same code in portable C;
libdcws_ref.so: the scalar reference (one channel, features input only).
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

BUILD = Path(__file__).resolve().parent.parent / "engine/kernel/build"
LIB = BUILD / "libdcws.so"
LIBS = {"opt": BUILD / "libdcws.so", "generic": BUILD / "libdcws_generic.so", "ref": BUILD / "libdcws_ref.so",
        "sse": BUILD / "libdcws_sse.so"}
_f = ctypes.POINTER(ctypes.c_float)
_fp = ctypes.POINTER(_f)
_l = ctypes.POINTER(ctypes.c_long)


class StreamKernel:
    def __init__(self, blob: str, lib: str | Path = LIB):
        lib = LIBS.get(str(lib), lib)
        self.ref = Path(lib).name == "libdcws_ref.so"
        self.lib = L = ctypes.CDLL(str(lib))
        L.dcws_load.restype = ctypes.c_void_p
        L.dcws_load.argtypes = [ctypes.c_char_p]
        L.dcws_open.restype = ctypes.c_void_p
        L.dcws_open.argtypes = [ctypes.c_void_p] if self.ref else [ctypes.c_void_p, ctypes.c_int]
        L.dcws_free.argtypes = L.dcws_close.argtypes = [ctypes.c_void_p]
        L.dcws_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        for fn in (L.dcws_push, L.dcws_flush):
            fn.restype = ctypes.c_long
        L.dcws_push.argtypes = [ctypes.c_void_p, _f, ctypes.c_long, _f, _f, ctypes.c_long]
        L.dcws_flush.argtypes = [ctypes.c_void_p, _f, _f, ctypes.c_long]
        if not self.ref:
            L.dcws_push_multi.restype = L.dcws_flush_multi.restype = ctypes.c_long
            L.dcws_push_multi.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, _fp, _l, _fp, _fp, _l, _l]
            L.dcws_flush_multi.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, _fp, _fp, _l, _l]
            if hasattr(L, "dcws_push_multi_aux"):
                L.dcws_push_multi_aux.restype = L.dcws_flush_multi_aux.restype = ctypes.c_long
                L.dcws_push_multi_aux.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, _fp, _l, _fp, _fp,
                                                  _fp, _l, _l]
                L.dcws_flush_multi_aux.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, _fp, _fp, _fp, _l,
                                                   _l]
            L.dcws_out_capacity.restype = L.dcws_flush_capacity.restype = ctypes.c_long
            L.dcws_out_capacity.argtypes = [ctypes.c_void_p, ctypes.c_long]
            L.dcws_flush_capacity.argtypes = [ctypes.c_void_p]
            L.dcws_state_bytes.restype = ctypes.c_long
            L.dcws_state_bytes.argtypes = [ctypes.c_void_p]
        if hasattr(L, "dcws_set_int8"):
            L.dcws_set_int8.restype = ctypes.c_int
            L.dcws_set_int8.argtypes = [ctypes.c_void_p, ctypes.c_int]
            L.dcws_int8_fast.restype = ctypes.c_int
            L.dcws_int8_fast.argtypes = []
        if hasattr(L, "dcws_set_attn8"):
            L.dcws_set_attn8.restype = ctypes.c_int
            L.dcws_set_attn8.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.m = L.dcws_load(str(blob).encode())
        if not self.m:
            raise ValueError(f"{blob}: not a streaming-kernel blob (v2)")
        info = (ctypes.c_int * 8)()
        L.dcws_info(self.m, info)
        self.d, self.layers, self.left, self.right, self.k, self.ncls, self.has_key, self.cap = list(info)

    def __del__(self):
        if getattr(self, "m", None):
            self.lib.dcws_free(self.m)

    @staticmethod
    def _ok(r: int, what: str) -> int:
        """Native return codes: -1 out of memory, -2 an output buffer too small (nothing consumed)."""
        if r < 0:
            raise RuntimeError(f"{what}: " + {-1: "out of memory", -2: "output buffer too small"}.get(r, str(r)))
        return r

    def set_int8(self, on: bool = True) -> bool:
        """int8 matrix layers (subnoise/quant.py's emulation in C). Returns whether this build's int8 is fast
        (AVX-VNNI / ARM dotprod) rather than portable C."""
        if not hasattr(self.lib, "dcws_set_int8"):
            raise ValueError("this kernel library has no int8 path")
        self._ok(self.lib.dcws_set_int8(self.m, int(on)), "dcws_set_int8")
        return bool(self.lib.dcws_int8_fast())

    def set_attn8(self, on: bool = True) -> None:
        """int8 attention products (subnoise/quant.attn_int8 in C) for streams opened from now on; independent of
        set_int8. Head widths 16, 24 or 32."""
        if not hasattr(self.lib, "dcws_set_attn8"):
            raise ValueError("this kernel library has no int8 attention")
        r = self.lib.dcws_set_attn8(self.m, int(on))
        if r == -3:
            raise ValueError("int8 attention: head width must be 16, 24 or 32")
        self._ok(r, "dcws_set_attn8")

    def state_bytes(self) -> int:
        return int(self.lib.dcws_state_bytes(self.m))

    def _open(self, mag: bool):
        if self.ref:
            if mag:
                raise ValueError("the reference takes normalised features only")
            return self.lib.dcws_open(self.m)
        return self.lib.dcws_open(self.m, int(mag))

    def run(self, x: np.ndarray, block: int = 16, mag: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """One stream, pushed `block` frames at a time (key: the key-down LOGIT, as the kernel returns it). x: features [T, in_ch, n_freq], or (mag) magnitudes
        [T, n_freq] normalised inside the kernel -> (log-probs [T', ncls], key-down logits [T'])."""
        x = np.ascontiguousarray(x, np.float32)
        t_out = (x.shape[0] - 1) // 2 + 1
        lp = np.zeros((t_out + 8, self.ncls), np.float32)
        key = np.zeros(t_out + 8, np.float32)
        ch = self._open(mag)
        n = 0
        try:
            for a in range(0, x.shape[0], block):
                b = min(x.shape[0], a + block)
                n += self._ok(self.lib.dcws_push(ch, x[a:b].ctypes.data_as(_f), b - a, lp[n:].ctypes.data_as(_f),
                                                 key[n:].ctypes.data_as(_f), len(key) - n), "dcws_push")
            n += self._ok(self.lib.dcws_flush(ch, lp[n:].ctypes.data_as(_f), key[n:].ctypes.data_as(_f),
                                              len(key) - n), "dcws_flush")
        finally:
            self.lib.dcws_close(ch)
        return lp[:n], key[:n]

    def run_aux(self, x: np.ndarray, block: int = 16, mag: bool = False):
        """One stream with every auxiliary logit -> (log-probs [T', ncls], key-down logits [T'], further auxiliary
        logits [T', n_aux - 1]: truncated start, truncated end, run together)."""
        x = np.ascontiguousarray(x, np.float32)
        t_out = (x.shape[0] - 1) // 2 + 9
        na = max(1, self.has_key - 1)
        lp = np.zeros((t_out, self.ncls), np.float32)
        key = np.zeros(t_out, np.float32)
        aux = np.zeros((t_out, na), np.float32)
        ch = (ctypes.c_void_p * 1)(self._open(mag))
        nout = (ctypes.c_long * 1)()
        n = 0
        L = self.lib
        try:
            for a in range(0, x.shape[0] + 1, block):
                b = min(x.shape[0], a + block)
                last = b >= x.shape[0]
                ins = (_f * 1)(x[a:].ctypes.data_as(_f))
                fr = (ctypes.c_long * 1)(b - a)
                lps, kys, axs = ((_f * 1)(arr[n:].ctypes.data_as(_f)) for arr in (lp, key, aux))
                mx = (ctypes.c_long * 1)(t_out - n)
                if b > a:
                    self._ok(L.dcws_push_multi_aux(ch, 1, ins, fr, lps, kys, axs, mx, nout), "dcws_push_multi_aux")
                    n += nout[0]
                if last:
                    lps, kys, axs = ((_f * 1)(arr[n:].ctypes.data_as(_f)) for arr in (lp, key, aux))
                    mx = (ctypes.c_long * 1)(t_out - n)
                    self._ok(L.dcws_flush_multi_aux(ch, 1, lps, kys, axs, mx, nout), "dcws_flush_multi_aux")
                    n += nout[0]
                    break
        finally:
            L.dcws_close(ch[0])
        return lp[:n], key[:n], aux[:n, :self.has_key - 1]

    def run_multi(self, xs: list[np.ndarray], block: int = 16, mag: bool = False):
        """Many streams in one batch (every push carries `block` frames of each still-running stream) ->
        [(log-probs, key)] per stream."""
        n = len(xs)
        xs = [np.ascontiguousarray(x, np.float32) for x in xs]
        outs = [(np.zeros(((x.shape[0] - 1) // 2 + 9, self.ncls), np.float32),
                 np.zeros((x.shape[0] - 1) // 2 + 9, np.float32)) for x in xs]
        chs = (ctypes.c_void_p * n)(*[self._open(mag) for _ in xs])
        if not all(chs):
            raise RuntimeError("dcws_open: out of memory")
        got = [0] * n
        nout = (ctypes.c_long * n)()
        try:
            T = max(x.shape[0] for x in xs)
            for a in range(0, T, block):
                ins = (_f * n)(*[x[min(a, len(x)):].ctypes.data_as(_f) for x in xs])
                fr = (ctypes.c_long * n)(*[max(0, min(block, len(x) - a)) for x in xs])
                lps = (_f * n)(*[o[0][g:].ctypes.data_as(_f) for o, g in zip(outs, got)])
                kys = (_f * n)(*[o[1][g:].ctypes.data_as(_f) for o, g in zip(outs, got)])
                mx = (ctypes.c_long * n)(*[len(o[1]) - g for o, g in zip(outs, got)])
                self._ok(self.lib.dcws_push_multi(chs, n, ins, fr, lps, kys, mx, nout), "dcws_push_multi")
                got = [g + nout[i] for i, g in enumerate(got)]
            lps = (_f * n)(*[o[0][g:].ctypes.data_as(_f) for o, g in zip(outs, got)])
            kys = (_f * n)(*[o[1][g:].ctypes.data_as(_f) for o, g in zip(outs, got)])
            mx = (ctypes.c_long * n)(*[len(o[1]) - g for o, g in zip(outs, got)])
            self._ok(self.lib.dcws_flush_multi(chs, n, lps, kys, mx, nout), "dcws_flush_multi")
            got = [g + nout[i] for i, g in enumerate(got)]
        finally:
            for c in chs:
                self.lib.dcws_close(c)
        return [(o[0][:g], o[1][:g]) for o, g in zip(outs, got)]
