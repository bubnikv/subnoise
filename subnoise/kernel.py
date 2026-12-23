"""ctypes binding of libdcwn.so, the DeepCW narrow fused kernel (engine/kernel/build.sh builds it)."""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parent.parent / "engine/kernel/build/libdcwn.so"
NUM_CLASSES = 42


class FusedKernel:
    def __init__(self, blob: str | Path, verify: bool = False, isa: str = "", lib: str | Path = LIB):
        self.lib = L = ctypes.CDLL(str(lib))
        L.dcwn_load.restype = ctypes.c_void_p
        L.dcwn_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        L.dcwn_free.argtypes = [ctypes.c_void_p]
        L.dcwn_out_frames.restype = ctypes.c_uint
        L.dcwn_out_frames.argtypes = [ctypes.c_uint]
        L.dcwn_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_char_p]
        L.dcwn_isa.restype = ctypes.c_char_p
        L.dcwn_isa.argtypes = [ctypes.c_void_p]
        err = ctypes.create_string_buffer(512)
        self.h = L.dcwn_load(str(blob).encode(), int(verify), isa.encode(), err, 512)
        if not self.h:
            raise RuntimeError(f"dcwn_load {blob}: {err.value.decode()}")

    @property
    def isa(self) -> str:
        return self.lib.dcwn_isa(self.h).decode()

    def __call__(self, tile: np.ndarray, isa: str = "") -> np.ndarray:
        """tile [T, 3] features -> log-probs [T', 42]."""
        tile = np.ascontiguousarray(tile, np.float32)
        T = tile.shape[0]
        out = np.empty((self.lib.dcwn_out_frames(T), NUM_CLASSES), np.float32)
        self.lib.dcwn_run(self.h, tile.ctypes.data, T, out.ctypes.data, isa.encode())
        return out

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.dcwn_free(self.h)
            self.h = None
