"""Test overs as SDRIAK's cw_bench keys them (engine/experiments/cw_bench/cw_bench.cpp), rendered as
3200 Hz audio for the narrow model's front end.

An over is "VVV " + a 12-token payload, keyed with ITU timing (1/3/1/3/7 dits), every run (marks,
gaps, lead and tail) scaled by 1 + U(-jitter, +jitter), raised-cosine edges of `edge_ms`, `lead_s` of
noise before and 2 s + `tail_s` after. Fading is cw_bench's: ITU-R F.1487 conditions as two equal
paths (the second delayed), or one flat path, each a unit-power Gaussian-Doppler process with spread
B = 2 sigma_f. SNR500 is the carrier (key-down, mean over the fading) over the noise in 500 Hz.

The signal and the noise are returned separately at unit scale, so one over is rendered once and
mixed at every SNR point: `audio = snr500_amplitude(snr) * signal + noise`. As in cw_bench, the
text, keying and noise of seed s are the same at every SNR and for every decoder.

Seeds and draws differ from cw_bench's (numpy, not std::mt19937): same distributions, other samples.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..sim.channel import gaussian_doppler_process
from ..sim.morse import MORSE

FS = 3200
CENTER_HZ = 800.0

# ITU-R F.1487 as cw_bench models them: (differential delay ms, Doppler spread Hz), two equal paths.
ITU = {
    "good": (0.5, 0.1), "moderate": (1.0, 0.5), "poor": (2.0, 1.0),
    "lowlat": (6.0, 10.0), "highlat": (3.0, 10.0), "highlat-poor": (7.0, 30.0),
}

TRAFFIC = ["CQ", "DE", "TEST", "5NN", "TU", "K", "UR", "RST"]
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ALNUM = LETTERS + "0123456789"
QSO_PREFIXES = ["OK1", "OK2", "OL5", "OM3", "DL1", "DK2", "DJ5", "G3", "G4", "M0", "F5", "F6", "I2", "IK4", "EA3",
                "EA5", "SP9", "SQ2", "HA5", "HA8", "ON4", "PA3", "LZ1", "YU1", "S5", "9A2", "UA3", "UR5", "LY2",
                "ES1", "OH2", "SM5", "LA9", "OZ1", "W1", "W6", "K3", "N2", "AA4", "KB9", "VE3", "VE7", "JA1",
                "JH8", "VK2", "VK3", "ZL1", "PY2", "LU1", "ZS6", "4X4", "UN7", "BV2"]
QSO_NAMES = ["PETR", "JAN", "PAVEL", "JOHN", "BOB", "HANS", "MIKE", "TOM", "KARL", "IVAN", "LUIS", "MARCO", "JOSE",
             "PIERRE", "KEN", "OLE", "ANDY", "STEVE"]
QSO_QTHS = ["PRAGUE", "BRNO", "BERLIN", "LONDON", "PARIS", "ROMA", "WIEN", "MADRID", "OSLO", "WARSAW", "TOKYO",
            "SYDNEY", "BOSTON", "OTTAWA", "LYON", "MUNICH", "ZAGREB"]
QSO_RST = ["599", "5NN", "579", "559", "589", "449", "339", "569"]


# ---- texts (cw_bench --text payload | letters | random | qso) -----------------------------------

def payload_text(rng: np.random.Generator) -> str:
    """12 tokens: traffic words or callsign-like (1-2 letters, a digit, 1-3 letters)."""
    out = []
    for _ in range(12):
        if rng.integers(2):
            out.append(TRAFFIC[rng.integers(len(TRAFFIC))])
        else:
            pre = "".join(LETTERS[rng.integers(26)] for _ in range(1 + rng.integers(2)))
            suf = "".join(LETTERS[rng.integers(26)] for _ in range(1 + rng.integers(3)))
            out.append(pre + str(rng.integers(10)) + suf)
    return " ".join(out)


def groups_text(rng: np.random.Generator, alphabet: str) -> str:
    """12 groups of 2-6 characters."""
    return " ".join("".join(alphabet[rng.integers(len(alphabet))] for _ in range(2 + rng.integers(5)))
                    for _ in range(12))


def _qso_call(rng):
    return QSO_PREFIXES[rng.integers(len(QSO_PREFIXES))] + "".join(LETTERS[rng.integers(26)]
                                                                  for _ in range(1 + rng.integers(3)))


def qso_text(rng: np.random.Generator) -> str:
    """Two different parts of a usual exchange: CQ, contest, ragchew, sign-off, QRZ."""
    me, dx = _qso_call(rng), _qso_call(rng)
    rst = QSO_RST[rng.integers(len(QSO_RST))]
    first = int(rng.integers(5))
    kinds = [first, (first + 1 + int(rng.integers(4))) % 5]
    parts = []
    for k in kinds:
        if k == 0:
            parts.append(f"CQ CQ DE {me} {me} K")
        elif k == 1:
            parts.append(f"{dx} TU 5NN {1 + rng.integers(999):03d} {me}")
        elif k == 2:
            parts.append(f"{dx} DE {me} GM TNX FER CALL UR RST {rst} {rst} NAME "
                         f"{QSO_NAMES[rng.integers(len(QSO_NAMES))]} QTH {QSO_QTHS[rng.integers(len(QSO_QTHS))]} BK")
        elif k == 3:
            parts.append(f"R R TNX FER QSO 73 73 {dx} DE {me} SK")
        else:
            parts.append(f"QRZ DE {me} {me} TEST")
    return " ".join(parts)


SHORT_ACKS = ["TU", "R", "R R", "5NN", "5NN TU", "TU 73", "73", "QRZ", "EE", "AGN", "NR", "CFM"]


def short_text(kind: str, rng: np.random.Generator) -> str:
    """Contest-style single transmissions: an acknowledgement, a callsign, or a callsign with report and serial."""
    if kind == "ack":
        return SHORT_ACKS[rng.integers(len(SHORT_ACKS))]
    call = _qso_call(rng)
    if kind == "call":
        return call
    if kind == "call_nr":
        return f"{call} 5NN {1 + rng.integers(999):03d}"
    raise ValueError(kind)


def make_text(kind: str, rng: np.random.Generator) -> str:
    if kind in ("ack", "call", "call_nr"):
        return short_text(kind, rng)
    if kind == "payload":
        return payload_text(rng)
    if kind == "letters":
        return groups_text(rng, LETTERS)
    if kind == "random":
        return groups_text(rng, ALNUM)
    if kind == "qso":
        return qso_text(rng)
    raise ValueError(kind)


# ---- keying ------------------------------------------------------------------------------------------

def envelope(text: str, wpm: float, jitter: float, lead_s: float, edge_ms: float, rng: np.random.Generator,
             fs: int = FS, pause_s: float = 0.0, pause_every: int = 3, farnsworth_wpm: float | None = None,
             fw_alternate: bool = False) -> np.ndarray:
    """cw_bench's envelope(): every run x (1 + U(-jitter, jitter)), 2 s of silence after the text,
    raised-cosine edges by a causal FIR of edge_ms. pause_s > 0: every pause_every-th word gap is that much
    longer (the text keeps one space there: a decoder must emit exactly one space across the pause)."""
    dit = 1.2 / wpm * fs
    runs: list[tuple[int, float]] = []
    # Farnsworth (ARRL): characters at wpm, the letter / word gaps stretched to 3 ta / 19 and 7 ta / 19 s for
    # the effective speed; fw_alternate: every other word only (a word is never half Farnsworth)
    fw = farnsworth_wpm is not None and farnsworth_wpm < wpm
    if fw:
        ta = (60.0 * wpm - 37.2 * farnsworth_wpm) / (farnsworth_wpm * wpm)
        fw_char, fw_word = 3.0 * ta / 19.0 * fs, 7.0 * ta / 19.0 * fs
    word = 0

    def run(n, v):
        runs.append((int(round(n * (1.0 + rng.uniform(-jitter, jitter)))), v))

    run(lead_s * fs, 0.0)
    gaps = 0
    for c in text:
        if c == " ":
            if fw and (not fw_alternate or word % 2 == 0):
                run(fw_word - fw_char, 0.0)
            else:
                run(4 * dit, 0.0)  # + the 3-dit character space = 7
            word += 1
            gaps += 1
            if pause_s > 0 and gaps % pause_every == 0:
                runs.append((int(round(pause_s * fs)), 0.0))
            continue
        code = MORSE.get(c)
        if not code:
            continue
        for i, el in enumerate(code):
            run(3 * dit if el == "-" else dit, 1.0)
            if i + 1 < len(code):
                run(dit, 0.0)
        run(fw_char if fw and (not fw_alternate or word % 2 == 0) else 3 * dit, 0.0)
    run(2.0 * fs, 0.0)
    e = np.concatenate([np.full(max(n, 0), v, np.float32) for n, v in runs])
    L = max(1, int(edge_ms * 1e-3 * fs))
    if L < 3:
        return e
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(L) / (L - 1))
    return (np.convolve(e, w / w.sum())[: e.size]).astype(np.float32)


# ---- conditions ------------------------------------------------------------------------------------------

@dataclass
class Condition:
    group: str
    label: str
    wpm: float = 24.0
    text: str = "payload"
    jitter: float = 0.03
    edge_ms: float = 5.0
    offset_hz: float = 10.0          # cw_bench's default: the tone 10 Hz from the channel centre
    fade: str = "none"               # none | itu:<name> | flat:<B>
    drift_hz_s: float = 0.0
    chirp: tuple[float, float] | None = None   # (Hz, ms): each key-down starts off and settles back
    wpm_step: float | None = None    # the text's second half at this speed, after the first's 2 s
    pause_s: float = 0.0             # > 0: every pause_every-th word gap that much longer
    pause_every: int = 3
    vvv: bool = True                 # "VVV " before the payload (cw_bench); False: the payload alone
    phase_reset: bool = False        # the oscillator restarts at each key-down: a random phase per mark
    fm_walk_hz: float = 0.0          # frequency random walk, its SD after 1 s (oscillator wander)
    freq_step_hz: float = 0.0        # a frequency step at the middle of the over
    qrm_offset_hz: float | None = None   # a second CW station this far above the target (its own text)
    qrm_db: float = 0.0              #   its level against the target
    qrm_wpm: float = 20.0
    pileup: tuple = ()               # more CW stations: ((offset Hz, level dB vs the target), ...), own texts
    qrn_rate_hz: float = 0.0         # lightning crashes (the training simulator's qrn_crashes) in the noise
    qrn_db: float = 20.0
    farnsworth_wpm: float | None = None   # Farnsworth: characters at wpm, gaps for this effective speed
    fw_alternate: bool = False       #   every other word only
    fixed_bin: int | None = None     # the decoder's line bin, fixed (a channel centred on the target)
    n_ant: int = 1                   # > 1: diversity, signal and noise [n_ant, n]; antenna 0 as with one
    ant_corr: float = 0.3            #   the antennas' fading correlation (the training simulator's default)
    lead_s: float = 2.0              # compare.py: --lead 2 --tail 6
    tail_s: float = 6.0
    snrs: list[float] = field(default_factory=list)
    overs_scale: float = 1.0


def fade_paths(fade: str) -> list[tuple[float, float, float]]:
    """[(power, spread_hz, delay_ms)]"""
    if fade == "none":
        return []
    kind, _, arg = fade.partition(":")
    if kind == "itu":
        d, b = ITU[arg]
        return [(0.5, b, 0.0), (0.5, b, d)]
    if kind == "flat":
        return [(1.0, float(arg), 0.0)]
    raise ValueError(fade)


def snr500_amplitude(snr_db: float, fs: int = FS) -> float:
    """Tone amplitude for SNR500 against unit-variance real white noise: (a^2/2) / (N0 * 500 Hz) with
    the one-sided N0 = 2 / fs."""
    return float(np.sqrt(2000.0 * 10 ** (snr_db / 10) / fs))


@dataclass
class Over:
    signal: np.ndarray   # float32 [n], unit tone amplitude (mean over the fading)
    noise: np.ndarray    # float32 [n], unit variance
    ref: str             # "VVV <payload>" (or the payload alone, Condition.vvv False)
    payload: str
    gain: np.ndarray | None = None   # n_ant > 1: [n_ant, n] complex channel gain per antenna (oracle combining)


def render_over(c: Condition, seed: int, fs: int = FS) -> Over:
    rng = np.random.default_rng([1000, seed])      # text and keying
    rng_ch = np.random.default_rng([5000, seed])   # fading
    rng_n = np.random.default_rng([7000, seed])    # noise
    pay = make_text(c.text, rng)
    ref = "VVV " + pay if c.vvv else pay
    if c.wpm_step:
        cut = ref.find(" ", len(ref) // 2)
        cut = len(ref) if cut < 0 else cut
        env = envelope(ref[:cut], c.wpm, c.jitter, c.lead_s, c.edge_ms, rng, fs, c.pause_s, c.pause_every,
                       c.farnsworth_wpm, c.fw_alternate)
        if cut < len(ref):
            env = np.concatenate([env, envelope(ref[cut + 1:], c.wpm_step, c.jitter, 0.0, c.edge_ms, rng, fs,
                                                c.pause_s, c.pause_every)])
    else:
        env = envelope(ref, c.wpm, c.jitter, c.lead_s, c.edge_ms, rng, fs, c.pause_s, c.pause_every,
                       c.farnsworth_wpm, c.fw_alternate)
    env = np.concatenate([env, np.zeros(int(c.tail_s * fs), np.float32)])
    n = env.size
    k = np.arange(n, dtype=np.float64)

    # the phase beyond the carrier: a linear drift and, per key-down, a decaying chirp offset
    f_extra = c.drift_hz_s * k / fs
    if c.chirp:
        hz, ms = c.chirp
        on = env > 0
        onset = np.flatnonzero(on & ~np.concatenate([[False], on[:-1]]))
        since = np.full(n, 1e9)
        if onset.size:
            last = np.maximum.accumulate(np.where(np.isin(k, onset), k, -1e18))
            since = np.where(last >= 0, k - last, 1e9)
        f_extra = f_extra + hz * np.exp(-since / (ms * 1e-3 * fs))
    rng_p = np.random.default_rng([9000, seed])   # phase stresses (other draws unchanged)
    if c.fm_walk_hz:
        f_extra = f_extra + np.cumsum(rng_p.normal(0.0, c.fm_walk_hz / np.sqrt(fs), n))
    if c.freq_step_hz:
        f_extra = f_extra + c.freq_step_hz * (k >= n // 2)
    phase = 2 * np.pi * ((CENTER_HZ + c.offset_hz) * k + np.cumsum(f_extra) - f_extra) / fs
    if c.phase_reset:
        on = env > 0
        run_id = np.cumsum(on & ~np.concatenate([[False], on[:-1]]))
        phase = phase + rng_p.uniform(0, 2 * np.pi, run_id.max() + 1)[run_id]

    paths = fade_paths(c.fade)
    na = c.n_ant
    rng_a = np.random.default_rng([15000, seed])      # the other antennas (antenna 0's draws unchanged)
    theta = np.concatenate([[0.0], rng_a.uniform(0, 2 * np.pi, na - 1)])   # their fixed relative phases
    rot = np.exp(1j * theta)
    sig = np.zeros((na, n), np.complex128)
    gain = np.zeros((na, n), np.complex128)
    if not paths:
        sig[:] = rot[:, None] * (env * np.exp(1j * phase))[None]
        gain[:] = rot[:, None]
    else:
        for power, spread, delay_ms in paths:
            g0 = gaussian_doppler_process(n, fs, spread, rng_ch).astype(np.complex128)
            gs = [g0] + [c.ant_corr * g0 + np.sqrt(1 - c.ant_corr ** 2) *
                         gaussian_doppler_process(n, fs, spread, rng_a).astype(np.complex128) for _ in range(na - 1)]
            d = delay_ms * 1e-3 * fs
            kd = k - d
            env_d = np.interp(kd, k, env, left=0.0)
            ph_d = np.interp(kd, k, phase, left=0.0)
            for a in range(na):
                sig[a] += np.sqrt(power) * rot[a] * gs[a] * env_d * np.exp(1j * ph_d)
                # the delayed path's carrier is rotated by its delay (2 ms at 810 Hz: ~10 rad): the oracle's gain
                # must carry that rotation (CODEX review 2026-12-24; without it ITU poor's oracle was ~1.5 dB low)
                gain[a] += np.sqrt(power) * rot[a] * gs[a] * np.exp(1j * (ph_d - phase))
    if c.qrm_offset_hz is not None:                # a second station, steady, its own text and speed
        rng_q = np.random.default_rng([11000, seed])
        eq = envelope(payload_text(rng_q), c.qrm_wpm, c.jitter, float(rng_q.uniform(0.0, 3.0)), c.edge_ms, rng_q, fs)
        eq = np.pad(eq, (0, max(0, n - eq.size)))[:n]
        fq = CENTER_HZ + c.offset_hz + c.qrm_offset_hz
        q = 10 ** (c.qrm_db / 20) * eq * np.exp(1j * (2 * np.pi * fq * k / fs + rng_q.uniform(0, 2 * np.pi)))
        sig += np.exp(1j * np.concatenate([[0.0], rng_a.uniform(0, 2 * np.pi, na - 1)]))[:, None] * q[None]
    for i, (off, db) in enumerate(c.pileup):        # pile-up callers: own texts, speeds, starts (own streams)
        rng_q = np.random.default_rng([11500 + i, seed])
        eq = envelope(payload_text(rng_q), float(rng_q.uniform(18, 32)), c.jitter, float(rng_q.uniform(0.0, 4.0)),
                      c.edge_ms, rng_q, fs)
        eq = np.pad(eq, (0, max(0, n - eq.size)))[:n]
        fq = CENTER_HZ + c.offset_hz + off
        q = 10 ** (db / 20) * eq * np.exp(1j * (2 * np.pi * fq * k / fs + rng_q.uniform(0, 2 * np.pi)))
        sig += q[None]
    noise = np.stack([rng_n.standard_normal(n)] + [np.random.default_rng([7000 + a, seed]).standard_normal(n)
                                                   for a in range(1, na)]).astype(np.float32)
    if c.qrn_rate_hz > 0:
        from subnoise.sim.noise import qrn_crashes
        noise = noise + qrn_crashes(na, n, fs, np.random.default_rng([13000, seed]), c.qrn_rate_hz, c.qrn_db)
    if na == 1:
        return Over(sig[0].real.astype(np.float32), noise[0], ref, pay)
    return Over(sig.real.astype(np.float32), noise, ref, pay, gain.astype(np.complex64))
