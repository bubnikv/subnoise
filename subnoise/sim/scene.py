"""Compose a band scene: target CW station + QRM stations + noise, through channel and receiver.

SNR convention: average target power (key down) relative to AWGN in a 2500 Hz bandwidth.
(SNR in the 50 Hz CW bandwidth is +17 dB higher.)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import noise as nz
from .channel import PRESETS, ChannelModel, apply_channel, random_channel
from .morse import KeyerStyle, fit_text, key_text, random_style
from .receiver import ReceiverConfig, random_receiver, receive
from .text import random_message


@dataclass
class TxImpairments:
    chirp_hz: float = 0.0  # frequency offset at key-down, decays with tau
    chirp_tau_ms: float = 20.0
    drift_hz: float = 0.0  # total linear drift over the window
    hum_depth: float = 0.0  # AM at 2x mains
    phase_noise_hz: float = 0.0


@dataclass
class Station:
    text: str | None = None  # None -> random
    style: KeyerStyle = field(default_factory=KeyerStyle)
    pitch_hz: float = 800.0
    snr_db: float = 20.0
    channel: ChannelModel = field(default_factory=lambda: PRESETS["static"])
    tx: TxImpairments = field(default_factory=TxImpairments)
    lead_s: float = 0.5  # start of keying relative to window start; negative = started earlier
    fit: bool = True  # trim text so the whole message fits in the window
    # If fit is False the transmission may run across both window edges; only characters
    # completely inside the window are labelled (partial characters at the edges are not).


@dataclass
class NoiseConfig:
    qrn_rate_hz: float = 0.0
    qrn_level_db: float = 20.0
    crackle_prob: float = 0.0
    crackle_level_db: float = 15.0
    powerline_db: float | None = None
    line_hz: float = 50.0
    carriers: list[tuple[float, float]] = field(default_factory=list)  # (freq, level dB re AWGN 2500)
    ssb: list[tuple[float, float]] = field(default_factory=list)  # (center, level dB)
    fsk: list[tuple[float, float, str]] = field(default_factory=list)  # (center, level dB, kind)
    radar_db: float | None = None


@dataclass
class SceneConfig:
    duration_s: float = 12.0
    fs: int = 3200
    n_ant: int = 1
    target: Station | None = field(default_factory=Station)  # None -> no target (empty label)
    qrm: list[Station] = field(default_factory=list)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    receiver: ReceiverConfig = field(default_factory=ReceiverConfig)


@dataclass
class Scene:
    audio: np.ndarray  # [n_ant, n] float32
    target_text: str
    target_spans: list[tuple[str, int, int]]
    config: SceneConfig


def snr_to_amplitude(snr_db: float, fs: float) -> float:
    """Tone amplitude giving `snr_db` against unit-variance white noise, 2500 Hz reference BW."""
    n0 = 2.0 / fs  # noise power per Hz for unit variance real noise over [0, fs/2]
    return float(np.sqrt(2.0 * 10 ** (snr_db / 10) * n0 * 2500.0))


def render_station(st: Station, cfg: SceneConfig, rng: np.random.Generator) -> tuple[np.ndarray, str, list]:
    fs, n = cfg.fs, int(round(cfg.duration_s * cfg.fs))
    text = st.text if st.text is not None else random_message(rng)
    if st.fit:
        text = fit_text(text, st.style, max(cfg.duration_s - st.lead_s - 0.4, 0.5), rng if st.text is None else None)
    pre = int(round(max(-st.lead_s, 0.0) * fs))  # samples keyed before the window
    lead = max(st.lead_s, 0.0)
    k = key_text(text, st.style, fs, rng, lead_s=lead, total_s=cfg.duration_s + pre / fs)
    if st.fit:  # Safety: estimate may be off for jittery keying; drop chars that run past the end.
        end_limit = n - int(0.15 * fs)
        while k.spans and k.spans[-1][2] > end_limit:
            text = text[: len(text) - 1].rstrip()
            k = key_text(text, st.style, fs, rng, lead_s=lead, total_s=cfg.duration_s)
    env, age = k.envelope[pre:pre + n], k.keydown_age[pre:pre + n]
    # Label: characters entirely inside the window, with the original word spacing.
    char_pos = [i for i, c in enumerate(text) if c != " "]
    inside = [j for j, (_, a, b) in enumerate(k.spans) if a >= pre and b <= pre + n]
    if inside:
        i0, i1 = char_pos[inside[0]], char_pos[inside[-1]]
        label = " ".join(text[i0:i1 + 1].split())
        spans = [(c, a - pre, b - pre) for j, (c, a, b) in enumerate(k.spans) if inside[0] <= j <= inside[-1]]
    else:
        label, spans = "", []
    t = np.arange(n) / fs
    f = st.pitch_hz + st.tx.drift_hz * (t / cfg.duration_s - 0.5)
    if st.tx.chirp_hz:
        f = f + st.tx.chirp_hz * np.exp(-age / (st.tx.chirp_tau_ms * 1e-3))
    if st.tx.phase_noise_hz:
        f = f + np.cumsum(rng.normal(0, st.tx.phase_noise_hz / np.sqrt(fs), n))
    phase = 2 * np.pi * np.cumsum(f) / fs + rng.uniform(0, 2 * np.pi)
    if st.tx.hum_depth:
        env = env * (1 + st.tx.hum_depth * np.sin(2 * np.pi * 100 * t + rng.uniform(0, 6.3)))
    x = (env * np.exp(1j * phase)).astype(np.complex64)
    y = apply_channel(x, fs, st.channel, cfg.n_ant, rng)
    return snr_to_amplitude(st.snr_db, fs) * y.real.astype(np.float32), label, spans


def render_scene(cfg: SceneConfig, rng: np.random.Generator) -> Scene:
    fs, n, na = cfg.fs, int(round(cfg.duration_s * cfg.fs)), cfg.n_ant
    x = nz.awgn(na, n, rng)
    text, spans = "", []
    if cfg.target is not None:
        sig, text, spans = render_station(cfg.target, cfg, rng)
        x += sig
    for st in cfg.qrm:
        x += render_station(st, cfg, rng)[0]
    nc = cfg.noise
    if nc.qrn_rate_hz > 0:
        x += nz.qrn_crashes(na, n, fs, rng, nc.qrn_rate_hz, nc.qrn_level_db)
    if nc.crackle_prob > 0:
        x += nz.crackle(na, n, rng, nc.crackle_prob, nc.crackle_level_db)
    if nc.powerline_db is not None:
        x += nz.powerline_noise(na, n, fs, rng, nc.line_hz, nc.powerline_db)
    for fhz, lvl in nc.carriers:
        x += snr_to_amplitude(lvl, fs) * nz.carrier(n, fs, fhz, rng)[None] * rng.uniform(0.3, 1.0, (na, 1))
    for fc, lvl in nc.ssb:
        g = 10 ** (lvl / 20) * np.sqrt(2500 * 2 / fs)
        x += g * nz.ssb_splatter(n, fs, rng, fc)[None] * rng.uniform(0.3, 1.0, (na, 1))
    for fc, lvl, kind in nc.fsk:
        sig = nz.fsk(n, fs, rng, fc, 170.0, 45.45, 2) if kind == "rtty" else nz.fsk(n, fs, rng, fc, 6.25, 6.25, 8)
        x += snr_to_amplitude(lvl, fs) * sig[None] * rng.uniform(0.3, 1.0, (na, 1))
    if nc.radar_db is not None:
        x += nz.radar_pulses(na, n, fs, rng, nc.radar_db)
    audio = receive(x, fs, cfg.receiver, rng)
    return Scene(audio=audio, target_text=text, target_spans=spans, config=cfg)


# --------------------------------------------------------------------------------------------
# Random scene sampling (curriculum knob: difficulty in [0, 1])
# --------------------------------------------------------------------------------------------

def random_tx(rng: np.random.Generator) -> TxImpairments:
    tx = TxImpairments()
    if rng.random() < 0.15:
        tx.chirp_hz = float(rng.normal(0, 15))
        tx.chirp_tau_ms = float(rng.uniform(5, 80))
    if rng.random() < 0.3:
        tx.drift_hz = float(rng.normal(0, 6))
    if rng.random() < 0.08:
        tx.hum_depth = float(rng.uniform(0.05, 0.4))
    if rng.random() < 0.1:
        tx.phase_noise_hz = float(rng.uniform(0.5, 5))
    return tx


def random_scene_config(rng: np.random.Generator, difficulty: float = 1.0, duration_s: float = 12.0,
                        n_ant: int = 1, center_hz: float = 800.0, snr_range=(-12.0, 25.0),
                        p_empty: float = 0.04) -> SceneConfig:
    d = float(np.clip(difficulty, 0.0, 1.0))
    cfg = SceneConfig(duration_s=duration_s, n_ant=n_ant)
    lo, hi = snr_range
    lo = hi - (hi - lo) * (0.3 + 0.7 * d)
    style = random_style(rng)
    target = Station(
        style=style,
        # Skimmer use: target is snapped to the nearest 12.5 Hz bin -> residual offset up to +-6.25 Hz.
        pitch_hz=center_hz + float(rng.uniform(-6.25, 6.25) * d + rng.normal(0, 1.0)),
        snr_db=float(rng.uniform(lo, hi)),
        channel=random_channel(rng, n_ant) if rng.random() < 0.3 + 0.7 * d else ChannelModel("static"),
        tx=random_tx(rng) if rng.random() < d else TxImpairments(),
        lead_s=float(rng.uniform(0.05, 2.0)),
    )
    if rng.random() < 0.4 * d:  # mid-transmission: chars cut at both edges are not labelled
        target.fit = False
        target.lead_s = float(rng.uniform(-3.0, 1.0))
    cfg.target = None if rng.random() < p_empty else target

    # QRM: other CW stations, some close to the target pitch (the hard case for a 25 Hz-wide model)
    n_qrm = rng.poisson(3.0 * d)
    for _ in range(n_qrm):
        near = rng.random() < 0.35
        off = float(rng.choice([-1, 1]) * (rng.uniform(25, 150) if near else rng.uniform(150, 700)))
        if rng.random() < 0.05 * d:
            off = float(rng.normal(0, 8))  # zero-beat pile-up
        cfg.qrm.append(Station(
            style=random_style(rng, (8, 45)),
            pitch_hz=float(np.clip(center_hz + off, 150, cfg.fs / 2 - 100)),
            snr_db=target.snr_db + float(rng.normal(0, 10)) + (5.0 if not near else 0.0),
            channel=random_channel(rng, n_ant),
            tx=random_tx(rng),
            lead_s=float(rng.uniform(-6, duration_s - 1)) if rng.random() < 0.7 else float(rng.uniform(0, 3)),
            fit=False,
        ))

    nc = cfg.noise
    if rng.random() < 0.4 * d:
        nc.qrn_rate_hz = float(np.exp(rng.uniform(np.log(0.1), np.log(8))))
        nc.qrn_level_db = float(rng.uniform(5, 35))
    if rng.random() < 0.25 * d:
        nc.crackle_prob = float(np.exp(rng.uniform(np.log(1e-4), np.log(1e-2))))
        nc.crackle_level_db = float(rng.uniform(5, 25))
    if rng.random() < 0.15 * d:
        nc.powerline_db = float(rng.uniform(0, 20))
        nc.line_hz = float(rng.choice([50.0, 60.0]))
    for _ in range(rng.poisson(0.5 * d)):
        nc.carriers.append((float(rng.uniform(200, 1500)), float(rng.uniform(-5, 30))))
    if rng.random() < 0.15 * d:
        nc.ssb.append((float(rng.uniform(300, 1500)), float(rng.uniform(-10, 15))))
    if rng.random() < 0.1 * d:
        nc.fsk.append((float(rng.uniform(300, 1400)), float(rng.uniform(-5, 20)), str(rng.choice(["rtty", "ft8"]))))
    if rng.random() < 0.05 * d:
        nc.radar_db = float(rng.uniform(0, 20))

    cfg.receiver = random_receiver(rng, center_hz, cfg.fs)
    return cfg
