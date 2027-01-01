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
        L.dcwn_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_char_p,
                               ctypes.c_void_p]
        L.dcwn_has_key.restype = ctypes.c_int
        L.dcwn_has_key.argtypes = [ctypes.c_void_p]
        L.dcwn_isa.restype = ctypes.c_char_p
        L.dcwn_isa.argtypes = [ctypes.c_void_p]
        if hasattr(L, "dcwn_set_int8"):
            L.dcwn_set_int8.restype = ctypes.c_char_p
            L.dcwn_set_int8.argtypes = [ctypes.c_void_p, ctypes.c_int]
        err = ctypes.create_string_buffer(512)
        self.h = L.dcwn_load(str(blob).encode(), int(verify), isa.encode(), err, 512)
        if not self.h:
            raise RuntimeError(f"dcwn_load {blob}: {err.value.decode()}")

    def set_int8(self, on: bool = True) -> str:
        """int8 matrix layers (DeepcwNarrowFused::set_int8) -> the int8 encoder in use ("vnni", "generic"), "" float."""
        if not hasattr(self.lib, "dcwn_set_int8"):
            raise RuntimeError("this libdcwn.so has no int8 path: rebuild it (engine/kernel/build.sh)")
        return self.lib.dcwn_set_int8(self.h, int(on)).decode()

    @property
    def isa(self) -> str:
        return self.lib.dcwn_isa(self.h).decode()

    @property
    def has_key(self) -> bool:
        return bool(self.lib.dcwn_has_key(self.h))

    def __call__(self, tile: np.ndarray, isa: str = "", with_key: bool = False):
        """tile [T, 3] features -> log-probs [T', 42], or with_key: (log-probs, key-down probability [T'])."""
        tile = np.ascontiguousarray(tile, np.float32)
        T = tile.shape[0]
        To = self.lib.dcwn_out_frames(T)
        out = np.empty((To, NUM_CLASSES), np.float32)
        key = np.empty(To, np.float32) if with_key else None
        self.lib.dcwn_run(self.h, tile.ctypes.data, T, out.ctypes.data, isa.encode(),
                          key.ctypes.data if with_key else None)
        return (out, key) if with_key else out

    def __del__(self):
        if getattr(self, "h", None):
            self.lib.dcwn_free(self.h)
            self.h = None
