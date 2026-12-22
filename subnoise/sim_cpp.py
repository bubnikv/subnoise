"""The C++ simulator (subnoise._csim, built by csim/build.sh) driven from subnoise's SceneConfig.

Step 1 of the port renders the target station, AWGN and the receiver. Scenes with other stations or
noise sources (QRM, QRN, interferers, power line) are not supported yet: `supported()` tells.
"""
from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np

from .sim.scene import SceneConfig
from .sim.text import random_message

try:
    from . import _csim
except ImportError:  # not built
    _csim = None

KEYERS = {"paddle": 0, "bug": 1, "straight": 2, "cootie": 3}
RAMPS = {"cosine": 0, "blackman_harris": 1, "hard": 2}


def available() -> bool:
    return _csim is not None


def supported(cfg: SceneConfig) -> bool:
    nc = cfg.noise
    return (not cfg.qrm and nc.qrn_rate_hz <= 0 and nc.crackle_prob <= 0 and nc.powerline_db is None
            and not nc.carriers and not nc.ssb and not nc.fsk and nc.radar_db is None)


def style_dict(s) -> dict:
    d = asdict(s)
    d["keyer"] = KEYERS[s.keyer]
    d["ramp"] = RAMPS[s.ramp]
    d["farnsworth_wpm"] = s.farnsworth_wpm or 0.0
    return d


def spec(cfg: SceneConfig, rng: np.random.Generator | None = None) -> dict:
    """The C++ scene spec. A target without text gets a random message here (and may lose words from
    its start when fitted, as the Python renderer does)."""
    d = {"duration_s": cfg.duration_s, "fs": cfg.fs, "n_ant": cfg.n_ant, "target": None,
         "receiver": {k: (v if v is not None else math.nan) for k, v in asdict(cfg.receiver).items()}}
    d["receiver"]["adc_bits"] = cfg.receiver.adc_bits or 0
    t = cfg.target
    if t is not None:
        text, trim = t.text, False
        if text is None:
            text, trim = random_message(rng if rng is not None else np.random.default_rng()), True
        ch = asdict(t.channel)
        for p in ch["paths"]:
            if p["rician_k_db"] is None:
                p["rician_k_db"] = math.nan
        d["target"] = {"text": text, "random_trim": trim, "fit": t.fit, "lead_s": t.lead_s,
                       "pitch_hz": t.pitch_hz, "snr_db": t.snr_db, "style": style_dict(t.style),
                       "channel": ch, "tx": asdict(t.tx)}
    return d


def render(cfg: SceneConfig, seed: int, rng: np.random.Generator | None = None, keep_audio: bool = False):
    """-> (features [n_ant, frames, 3], label, audio [n_ant, n] or empty)"""
    if not supported(cfg):
        raise ValueError("the C++ simulator does not render this scene's QRM or noise sources yet")
    return _csim.render(spec(cfg, rng), int(seed), keep_audio)


class CppStream:
    """Training batches from the C++ simulator, rendered on `threads` C++ threads up to `depth` batches
    ahead of the trainer. Iterating yields (feats [B, n_ant, T, 3], targets, target lengths, SNR500) as
    torch tensors, the form of subnoise.data.collate. `difficulty` is read when a batch is claimed.
    The sampler draws only the impairments the C++ renderer has (sim_cpp.rendered_impairments())."""

    def __init__(self, seed: int, batch: int, threads: int, depth: int = 8, duration_s: float = 12.0,
                 n_ant: int = 1, difficulty: float = 1.0, snr_range=(-12.0, 30.0), p_empty: float = 0.04,
                 pin_memory: bool = False):
        self._s = _csim.BatchStream(seed, batch, threads, depth, duration_s, n_ant, snr_range[0], snr_range[1],
                                    p_empty, _csim.RENDERED_IMPAIRMENTS, difficulty)
        self.pin_memory = pin_memory

    @property
    def difficulty(self) -> float:
        return self._s.difficulty

    @difficulty.setter
    def difficulty(self, v: float) -> None:
        self._s.difficulty = float(v)

    def __iter__(self):
        import torch
        while True:
            f, t, n, s = self._s.next()
            f = torch.from_numpy(f)
            yield (f.pin_memory() if self.pin_memory else f), torch.from_numpy(t), torch.from_numpy(n), torch.from_numpy(s)


def rendered_impairments() -> list[str]:
    return [k for i, k in enumerate(_csim.IMPAIRMENTS) if (_csim.RENDERED_IMPAIRMENTS >> i) & 1]
