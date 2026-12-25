"""Compose a band scene: target CW station + QRM stations + noise, through channel and receiver.

SNR convention: SNR500, the target's key-down power (mean over the fading) over the AWGN in 500 Hz,
as SDRIAK's cw_bench, ionospotter and the eval bench (subnoise/eval) use it. SNR in 2500 Hz, e04's
convention, is 7 dB lower.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import noise as nz
from .channel import PRESETS, ChannelModel, apply_channel, random_channel
from .morse import KeyerStyle, estimate_duration, fit_text, key_text, random_style
from .receiver import ReceiverConfig, random_receiver, receive
from .text import random_message, short_message


@dataclass
class TxImpairments:
    chirp_hz: float = 0.0  # frequency offset at key-down, decays with tau
    chirp_tau_ms: float = 20.0
    drift_hz_s: float = 0.0  # linear frequency drift, Hz/s
    hum_depth: float = 0.0  # AM at 2x mains
    phase_noise_hz: float = 0.0
    phase_reset: bool = False  # keyed oscillator: a random carrier phase at each key-down
    step_hz: float = 0.0  # a frequency step from step_t (s) on (RIT, retune)
    step_t: float = 0.0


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
    end_margin_s: float | None = None  # set (fit only): shift the text so its last mark ends this long before the end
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


REF_BW_HZ = 500.0


def snr_to_amplitude(snr_db: float, fs: float) -> float:
    """Tone amplitude giving `snr_db` (SNR500) against unit-variance white noise."""
    n0 = 2.0 / fs  # noise power per Hz for unit variance real noise over [0, fs/2]
    return float(np.sqrt(2.0 * 10 ** (snr_db / 10) * n0 * REF_BW_HZ))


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
    if st.fit and st.end_margin_s is not None and k.spans:   # end-edge clip: shift the keying to the window end
        shift = n - int(round(st.end_margin_s * fs)) - k.spans[-1][2]
        if shift > 0:
            L = len(k.envelope)
            sh = lambda a, fill: np.concatenate([np.full(min(shift, L), fill, a.dtype), a[:L - min(shift, L)]])
            k.envelope, k.gate = sh(k.envelope, 0), sh(k.gate, 0)
            k.keydown_age = sh(k.keydown_age, 1e9)
            k.spans = [(c, a + shift, b + shift) for c, a, b in k.spans]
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
    f = st.pitch_hz + st.tx.drift_hz_s * (t - 0.5 * cfg.duration_s)
    if st.tx.chirp_hz:
        f = f + st.tx.chirp_hz * np.exp(-age / (st.tx.chirp_tau_ms * 1e-3))
    if st.tx.phase_noise_hz:
        f = f + np.cumsum(rng.normal(0, st.tx.phase_noise_hz / np.sqrt(fs), n))
    if st.tx.step_hz:
        f = f + st.tx.step_hz * (t >= st.tx.step_t)
    phase = 2 * np.pi * np.cumsum(f) / fs + rng.uniform(0, 2 * np.pi)
    if st.tx.phase_reset:
        run = np.cumsum(age == 0)
        phase = phase + rng.uniform(0, 2 * np.pi, int(run.max()) + 1)[run]
    if st.tx.hum_depth:
        env = env * (1 + st.tx.hum_depth * np.sin(2 * np.pi * 100 * t + rng.uniform(0, 6.3)))
    x = (env * np.exp(1j * phase)).astype(np.complex64)
    y = apply_channel(x, fs, st.channel, cfg.n_ant, rng)
    return snr_to_amplitude(st.snr_db, fs) * y.real.astype(np.float32), label, spans


def add_noise(x: np.ndarray, nc: NoiseConfig, fs: int, rng: np.random.Generator) -> None:
    """Every noise and interference source of `nc` added into x [n_ant, n], in place."""
    na, n = x.shape
    if nc.qrn_rate_hz > 0:
        x += nz.qrn_crashes(na, n, fs, rng, nc.qrn_rate_hz, nc.qrn_level_db)
    if nc.crackle_prob > 0:
        x += nz.crackle(na, n, rng, nc.crackle_prob, nc.crackle_level_db)
    if nc.powerline_db is not None:
        x += nz.powerline_noise(na, n, fs, rng, nc.line_hz, nc.powerline_db)
    for fhz, lvl in nc.carriers:
        x += snr_to_amplitude(lvl, fs) * nz.carrier(n, fs, fhz, rng)[None] * rng.uniform(0.3, 1.0, (na, 1))
    for fc, lvl in nc.ssb:
        g = 10 ** (lvl / 20) * np.sqrt(REF_BW_HZ * 2 / fs)
        x += g * nz.ssb_splatter(n, fs, rng, fc)[None] * rng.uniform(0.3, 1.0, (na, 1))
    for fc, lvl, kind in nc.fsk:
        sig = nz.fsk(n, fs, rng, fc, 170.0, 45.45, 2) if kind == "rtty" else nz.fsk(n, fs, rng, fc, 6.25, 6.25, 8)
        x += snr_to_amplitude(lvl, fs) * sig[None] * rng.uniform(0.3, 1.0, (na, 1))
    if nc.radar_db is not None:
        x += nz.radar_pulses(na, n, fs, rng, nc.radar_db)


def render_scene(cfg: SceneConfig, rng: np.random.Generator) -> Scene:
    fs, n, na = cfg.fs, int(round(cfg.duration_s * cfg.fs)), cfg.n_ant
    x = nz.awgn(na, n, rng)
    text, spans = "", []
    if cfg.target is not None:
        sig, text, spans = render_station(cfg.target, cfg, rng)
        x += sig
    for st in cfg.qrm:
        x += render_station(st, cfg, rng)[0]
    add_noise(x, cfg.noise, fs, rng)
    audio = receive(x, fs, cfg.receiver, rng)
    return Scene(audio=audio, target_text=text, target_spans=spans, config=cfg)


# --------------------------------------------------------------------------------------------
# Random scene sampling: a clean baseline plus a few impairments (curriculum knob: difficulty)
# --------------------------------------------------------------------------------------------
#
# Every scene starts as one station on a static channel through a benign receiver. Then K impairments
# are drawn without replacement from IMPAIRMENTS by weight, K ~ Poisson(MEAN_IMPAIRMENTS * difficulty)
# capped at MAX_IMPAIRMENTS, so most scenes carry one or two effects and their causes stay separable.
# Ranges cover the eval bench's grid (subnoise/eval) and the narrow model's known failures
# (docs/REVIEW.md §9): 45-50 WPM, 10-30 Hz flutter, 2 Hz/s drift, slow digits.

WPM_RANGE = (8.0, 50.0)
SNR500_RANGE = (-12.0, 30.0)
SNR500_EASY_FLOOR = 10.0          # the SNR floor at difficulty 0 (it falls to SNR500_RANGE[0] at 1)
MEAN_IMPAIRMENTS = 1.6
MAX_IMPAIRMENTS = 4
P_EMPTY = 0.04                    # no target: the label is empty
# The receiver's AGC (and its pumping) in this share of scenes. Off by default: the target use is a
# steady IQ stream at a constant gain, and how DeepCW was trained is unknown. An AGC-capable model (for
# rig audio) can be trained by raising it.
P_AGC = 0.0

IMPAIRMENTS: dict[str, float] = {
    "fading": 3.0,       # a Watterson preset (ITU/CCIR, mid/low/high latitude, flutter, NVIS)
    "drift": 1.0,        # the target drifts up to +-2.5 Hz/s
    "chirp": 0.5,        # each key-down starts off frequency and settles
    "tx_misc": 0.3,      # hum AM, phase noise
    "cut": 1.0,          # the window opens and closes mid-transmission
    "qrm_near": 1.0,     # 1-2 stations 25-150 Hz away
    "qrm_far": 0.8,      # 1-4 stations 150-700 Hz away
    "cochannel": 0.5,    # a weaker station within +-40 Hz of the target
    "impulses": 1.0,     # QRN crashes and/or crackle
    "interferers": 0.6,  # carriers, SSB splatter, RTTY/FT8, radar
    "powerline": 0.3,    # mains-harmonic buzz
    "receiver": 0.6,     # a harsh receiver: narrow filter, clipping, few ADC bits, blanker (fast AGC if p_agc)
}


def random_tx(rng: np.random.Generator, kinds: set[str]) -> TxImpairments:
    tx = TxImpairments()
    if "drift" in kinds:
        tx.drift_hz_s = float(rng.choice([-1, 1]) * np.exp(rng.uniform(np.log(0.05), np.log(2.5))))
    if "chirp" in kinds:
        tx.chirp_hz = float(np.clip(rng.normal(0, 15), -40, 40))
        tx.chirp_tau_ms = float(rng.uniform(5, 80))
    if "tx_misc" in kinds:
        if rng.random() < 0.5:
            tx.hum_depth = float(rng.uniform(0.05, 0.4))
        else:
            tx.phase_noise_hz = float(rng.uniform(0.5, 5))
    return tx


def benign_receiver(rng: np.random.Generator, pitch_hz: float, p_agc: float = P_AGC) -> ReceiverConfig:
    bw = float(np.exp(rng.uniform(np.log(250), np.log(2700))))
    lo = max(50.0, pitch_hz - bw * rng.uniform(0.3, 0.7))
    r = ReceiverConfig(filter_low_hz=lo, filter_high_hz=max(lo + bw, pitch_hz + 100), filter_edge_hz=float(rng.uniform(20, 150)))
    r.agc = rng.random() < p_agc
    r.agc_attack_ms = float(rng.uniform(1, 10))
    r.agc_decay_ms = float(np.exp(rng.uniform(np.log(150), np.log(2000))))
    r.agc_hang_ms = float(rng.choice([0.0, rng.uniform(50, 500)]))
    r.agc_max_gain_db = float(rng.uniform(40, 90))
    r.clip_level = None
    r.adc_bits = int(rng.choice([16, 16, 24]))
    r.blanker_threshold = None
    return r


def harsh_receiver(rng: np.random.Generator, pitch_hz: float, fs: float, p_agc: float = P_AGC) -> ReceiverConfig:
    r = random_receiver(rng, pitch_hz, fs)
    r.agc = rng.random() < p_agc
    if rng.random() < 0.4:  # a narrow CW filter
        bw = float(rng.uniform(100, 300))
        r.filter_low_hz = pitch_hz - bw * rng.uniform(0.35, 0.65)
        r.filter_high_hz = r.filter_low_hz + bw
    return r


def _impairment_count(rng: np.random.Generator, d: float) -> int:
    return int(min(rng.poisson(MEAN_IMPAIRMENTS * d), MAX_IMPAIRMENTS))


def random_scene_config(rng: np.random.Generator, difficulty: float = 1.0, duration_s: float = 12.0,
                        n_ant: int = 1, center_hz: float = 800.0, snr_range=SNR500_RANGE,
                        p_empty: float = P_EMPTY, force: set[str] | None = None, p_agc: float = P_AGC,
                        p_pauses: float = 0.0, p_short: float = 0.0, p_phase: float = 0.0,
                        p_edge: float = 0.0, p_farnsworth: float = 0.0) -> SceneConfig:
    """force: impairments to apply regardless of the draw (tests and diagnostics); p_agc: the share of
    scenes whose receiver has an AGC."""
    d = float(np.clip(difficulty, 0.0, 1.0))
    cfg = SceneConfig(duration_s=duration_s, n_ant=n_ant)
    names = list(IMPAIRMENTS)
    w = np.array([IMPAIRMENTS[k] for k in names])
    k = _impairment_count(rng, d)
    kinds = set(rng.choice(names, size=k, replace=False, p=w / w.sum())) if k else set()
    kinds |= force or set()

    lo, hi = snr_range
    lo = SNR500_EASY_FLOOR + (lo - SNR500_EASY_FLOOR) * d
    target = Station(
        style=random_style(rng, WPM_RANGE),
        # a skimmer centres the 3-bin tile on the nearest 12.5 Hz bin: the residual offset is up to +-6.25 Hz
        pitch_hz=center_hz + float(rng.uniform(-6.25, 6.25)),
        snr_db=float(rng.uniform(lo, hi)),
        channel=random_channel(rng, n_ant) if "fading" in kinds else ChannelModel("static"),
        tx=random_tx(rng, kinds),
        lead_s=float(rng.uniform(0.05, 2.0)),
    )
    if p_pauses > 0 and rng.random() < p_pauses:  # the target pauses 1-6 s at some word gaps (one space each)
        target.style.pause_prob = float(rng.uniform(0.1, 0.4))
    if p_short > 0 and rng.random() < p_short:  # one short transmission, anywhere, noise around it
        target.text = short_message(rng)
        room = duration_s - estimate_duration(target.text, target.style) - 0.5
        target.lead_s = float(rng.uniform(0.05, max(0.1, room)))
    if p_edge > 0 and rng.random() < p_edge:  # clips cut tight: first mark at the start, or last mark at the end
        if rng.random() < 0.5:
            target.lead_s = float(rng.uniform(0.0, 0.03))
        else:
            target.end_margin_s = float(rng.uniform(0.0, 0.03))
    if p_phase > 0 and rng.random() < p_phase:  # phase impairments: keyed oscillator, wander, a frequency step
        reset, wander, step = rng.random() < 0.35, rng.random() < 0.5, rng.random() < 0.3
        target.tx.phase_reset = bool(reset)
        if wander or not (reset or step):
            target.tx.phase_noise_hz = max(target.tx.phase_noise_hz, float(np.exp(rng.uniform(np.log(0.1), np.log(3.0)))))
        if step:
            target.tx.step_hz = float(rng.choice([-1, 1]) * rng.uniform(2.0, 8.0))
            target.tx.step_t = float(rng.uniform(1.0, duration_s - 1.0))
    if p_farnsworth > 0 and rng.random() < p_farnsworth:  # Farnsworth: fast characters, stretched gaps
        target.style.wpm = float(rng.uniform(15.0, 25.0))
        target.style.farnsworth_wpm = float(rng.uniform(5.0, min(15.0, target.style.wpm - 3.0)))
        # the whole transmission, or (40 %) a share of its words, each word entirely
        target.style.farnsworth_word_prob = 1.0 if rng.random() < 0.6 else float(rng.uniform(0.2, 0.6))
    if "cut" in kinds:  # characters cut at either edge are not labelled
        target.fit = False
        target.lead_s = float(rng.uniform(-3.0, 1.0))
    cfg.target = None if rng.random() < p_empty else target

    def other(off_hz: float, snr_db: float) -> Station:
        return Station(style=random_style(rng, (8, 45)),
                       pitch_hz=float(np.clip(center_hz + off_hz, 150, cfg.fs / 2 - 100)),
                       snr_db=snr_db, channel=random_channel(rng, n_ant), tx=random_tx(rng, set()),
                       lead_s=float(rng.uniform(-6, duration_s - 1)) if rng.random() < 0.7 else float(rng.uniform(0, 3)),
                       fit=False)

    if "qrm_near" in kinds:
        for _ in range(1 + rng.integers(2)):
            cfg.qrm.append(other(rng.choice([-1, 1]) * rng.uniform(25, 150), target.snr_db + rng.normal(0, 8)))
    if "qrm_far" in kinds:
        for _ in range(1 + rng.integers(4)):
            cfg.qrm.append(other(rng.choice([-1, 1]) * rng.uniform(150, 700), target.snr_db + rng.normal(5, 10)))
    if "cochannel" in kinds:
        cfg.qrm.append(other(rng.choice([-1, 1]) * rng.uniform(8, 40), target.snr_db - rng.uniform(6, 20)))

    nc = cfg.noise
    if "impulses" in kinds:
        if rng.random() < 0.7:
            nc.qrn_rate_hz = float(np.exp(rng.uniform(np.log(0.1), np.log(8))))
            nc.qrn_level_db = float(rng.uniform(5, 35))
        if nc.qrn_rate_hz == 0 or rng.random() < 0.3:
            nc.crackle_prob = float(np.exp(rng.uniform(np.log(1e-4), np.log(1e-2))))
            nc.crackle_level_db = float(rng.uniform(5, 25))
    if "interferers" in kinds:
        for _ in range(1 + rng.integers(2)):
            kind = rng.choice(["carrier", "ssb", "fsk", "radar"], p=[0.4, 0.25, 0.25, 0.1])
            if kind == "carrier":
                f = center_hz + rng.choice([-1, 1]) * rng.uniform(40, 700)
                nc.carriers.append((float(f), float(rng.uniform(0, 35))))
            elif kind == "ssb":
                nc.ssb.append((float(rng.uniform(300, 1500)), float(rng.uniform(-5, 20))))
            elif kind == "fsk":
                nc.fsk.append((float(rng.uniform(300, 1400)), float(rng.uniform(0, 25)), str(rng.choice(["rtty", "ft8"]))))
            else:
                nc.radar_db = float(rng.uniform(0, 20))
    if "powerline" in kinds:
        nc.powerline_db = float(rng.uniform(0, 20))
        nc.line_hz = float(rng.choice([50.0, 60.0]))

    cfg.receiver = (harsh_receiver(rng, center_hz, cfg.fs, p_agc) if "receiver" in kinds
                    else benign_receiver(rng, center_hz, p_agc))
    return cfg
