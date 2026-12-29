"""The C++ simulator (subnoise._csim, built by csim/build.sh): scenes from subnoise's SceneConfig
(`render`), and training batches sampled and rendered on C++ threads (`CppStream`)."""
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
    """Every SceneConfig the Python sampler makes renders in C++."""
    return True


def style_dict(s) -> dict:
    d = asdict(s)
    d["keyer"] = KEYERS[s.keyer]
    d["ramp"] = RAMPS[s.ramp]
    d["farnsworth_wpm"] = s.farnsworth_wpm or 0.0
    return d


def _station(t, rng) -> dict:
    """A station without text gets a random message here (a fitted one may then lose words from its
    start, as the Python renderer does)."""
    text, trim = t.text, False
    if text is None:
        text, trim = random_message(rng), True
    ch = asdict(t.channel)
    for p in ch["paths"]:
        if p["rician_k_db"] is None:
            p["rician_k_db"] = math.nan
    return {"text": text, "random_trim": trim, "fit": t.fit, "lead_s": t.lead_s, "pitch_hz": t.pitch_hz,
            "snr_db": t.snr_db, "style": style_dict(t.style), "channel": ch, "tx": asdict(t.tx),
            "end_margin_s": t.end_margin_s}


def noise_dict(nc) -> dict:
    d = asdict(nc)
    for k in ("powerline_db", "radar_db"):
        if d[k] is None:
            d[k] = math.nan
    d["carriers"] = [tuple(x) for x in nc.carriers]
    d["ssb"] = [tuple(x) for x in nc.ssb]
    d["fsk"] = [tuple(x) for x in nc.fsk]
    return d


def spec(cfg: SceneConfig, rng: np.random.Generator | None = None) -> dict:
    """The C++ scene spec of a SceneConfig."""
    rng = rng if rng is not None else np.random.default_rng()
    d = {"duration_s": cfg.duration_s, "fs": cfg.fs, "n_ant": cfg.n_ant, "target": None,
         "receiver": {k: (v if v is not None else math.nan) for k, v in asdict(cfg.receiver).items()},
         "qrm": [_station(s, rng) for s in cfg.qrm], "noise": noise_dict(cfg.noise)}
    d["receiver"]["adc_bits"] = cfg.receiver.adc_bits or 0
    if cfg.target is not None:
        d["target"] = _station(cfg.target, rng)
    return d


def render(cfg: SceneConfig, seed: int, rng: np.random.Generator | None = None, keep_audio: bool = False,
           bed: np.ndarray | None = None, feat_norm: int = 0):
    """-> (features [n_ant, frames, 3], label, audio [n_ant, n] or empty, key-down share [out_frames],
    instantaneous SNR500 [out_frames] (NaN without a target)). bed: a recorded noise bed [duration_s * fs]
    (scripts/ok1hra_noisebed.py) in place of the white floor."""
    if bed is None:
        return _csim.render(spec(cfg, rng), int(seed), keep_audio, feat_norm)
    return _csim.render(spec(cfg, rng), int(seed), keep_audio, feat_norm, np.ascontiguousarray(bed, np.float32))


REPRS = {"mag": 0, "logpolar": 1, "linear": 2}   # FeatureCfg::repr


class CppStream:
    """Training batches from the C++ simulator, rendered on `threads` C++ threads up to `depth` batches
    ahead of the trainer. Iterating yields (feats [B, n_ant, T, 3], targets, target lengths, SNR500) as
    torch tensors, the form of subnoise.data.collate, then the per-output-frame truth of the target: key-down
    share [B, T'] and instantaneous SNR500 [B, T'] (NaN without a target). `difficulty` is read when a batch is
    claimed.
    The sampler draws only the impairments the C++ renderer has (sim_cpp.rendered_impairments()).
    beds / p_bed: p_bed of the scenes take a recorded noise bed in place of the white floor (an own random stream:
    the scenes are otherwise those of p_bed = 0)."""

    def __init__(self, seed: int, batch: int, threads: int, depth: int = 8, duration_s: float = 12.0,
                 n_ant: int = 1, difficulty: float = 1.0, snr_range=(-12.0, 30.0), p_empty: float = 0.04,
                 pin_memory: bool = False, p_agc: float = 0.0, p_pauses: float = 0.0, feat_norm: str = "window",
                 p_short: float = 0.0, feat_repr: str = "mag", p_phase: float = 0.0, p_edge: float = 0.0,
                 p_farnsworth: float = 0.0, p_broad: float = 0.0, beds: np.ndarray | None = None, p_bed: float = 0.0,
                 p_trunc: float = 0.0, trunc_rule: bool = False, p_prosign: float = 0.0, short_win: int = 0,
                 curriculum_steps: int = 0, prosign_word: float = 0.2, p_fast: float = 0.0, p_cochannel: float = 0.0):
        args = (seed, batch, threads, depth, duration_s, n_ant, snr_range[0], snr_range[1], p_empty,
                _csim.RENDERED_IMPAIRMENTS, difficulty, p_agc, p_pauses, {"window": 0, "running": 1}[feat_norm], p_short,
                REPRS[feat_repr], p_phase, p_edge, p_farnsworth)
        # p_broad only when used: a library built before it (still mapped by a running trainer) takes 19 arguments
        if prosign_word != 0.2 or p_fast > 0 or p_cochannel > 0:   # sampler options of 29 Dec: the full argument list
            use_beds = p_bed > 0 and beds is not None
            self._s = _csim.BatchStream(*args, p_broad, np.ascontiguousarray(beds, np.float32) if use_beds else None,
                                        p_bed if use_beds else 0.0, p_trunc, bool(trunc_rule), p_prosign, int(short_win),
                                        int(curriculum_steps), float(prosign_word), float(p_fast), float(p_cochannel))
        elif short_win > 0 or curriculum_steps > 0:   # multi-resolution / a per-batch-index curriculum (deterministic
            use_beds = p_bed > 0 and beds is not None   # batches): the full argument list
            self._s = _csim.BatchStream(*args, p_broad, np.ascontiguousarray(beds, np.float32) if use_beds else None,
                                        p_bed if use_beds else 0.0, p_trunc, bool(trunc_rule), p_prosign, int(short_win),
                                        int(curriculum_steps))
        elif trunc_rule or p_trunc > 0 or p_prosign > 0:   # truncation rule / run-together prosigns (+ their targets)
            use_beds = p_bed > 0 and beds is not None
            self._s = _csim.BatchStream(*args, p_broad, np.ascontiguousarray(beds, np.float32) if use_beds else None,
                                        p_bed if use_beds else 0.0, p_trunc, bool(trunc_rule), p_prosign)
        elif p_bed > 0 and beds is not None:     # recorded noise beds [n, duration_s * 3200] (copied into the stream)
            self._s = _csim.BatchStream(*args, p_broad, np.ascontiguousarray(beds, np.float32), p_bed)
        else:
            self._s = _csim.BatchStream(*args, p_broad) if p_broad else _csim.BatchStream(*args)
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
            f, t, n, s, k, si, *tr = self._s.next()     # tr: (trunc start, trunc end, joined) targets [B, T']
            f = torch.from_numpy(f)
            yield ((f.pin_memory() if self.pin_memory else f), torch.from_numpy(t), torch.from_numpy(n),
                   torch.from_numpy(s), torch.from_numpy(k), torch.from_numpy(si)) + tuple(torch.from_numpy(x) for x in tr)


def rendered_impairments() -> list[str]:
    return [k for i, k in enumerate(_csim.IMPAIRMENTS) if (_csim.RENDERED_IMPAIRMENTS >> i) & 1]
