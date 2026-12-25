"""CW keying simulator: text -> shaped key-down envelope with realistic operator timing."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MORSE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.", "G": "--.", "H": "....",
    "I": "..", "J": ".---", "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---", "P": ".--.",
    "Q": "--.-", "R": ".-.", "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..", "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.", ",": "--..--", ".": ".-.-.-",
    "/": "-..-.", "?": "..--..",
}


@dataclass
class KeyerStyle:
    wpm: float = 20.0
    farnsworth_wpm: float | None = None  # effective (overall) speed; char speed = wpm
    # with farnsworth_wpm: the share of words sent Farnsworth-spaced (decided per word, at its start: a word is
    # never half normal, half Farnsworth); 1: the whole transmission
    farnsworth_word_prob: float = 1.0
    keyer: str = "paddle"  # paddle | bug | straight | cootie
    weight: float = 3.0  # dah / dit length ratio
    dit_ratio: float = 1.0  # mark length scale for dits (heavy/light keying), applied to marks only
    element_gap: float = 1.0  # in dits
    char_gap: float = 3.0
    word_gap: float = 7.0
    jitter: float = 0.02  # relative std of each manually timed interval
    speed_drift: float = 0.0  # relative std of slow speed random walk over the message
    rise_ms: float = 5.0  # edge time; <1 ms gives key clicks
    ramp: str = "cosine"  # cosine | blackman_harris (MorseRunner) | hard
    on_off_imbalance: float = 0.0  # marks longer (+) / shorter (-) by this fraction of a dit (DeepCW)
    # long pauses: a word gap becomes a pause of log-uniform [pause_min_s, pause_max_s] with this probability
    # (the label keeps one space); 0: none
    pause_prob: float = 0.0
    pause_min_s: float = 1.0
    pause_max_s: float = 6.0

    @property
    def mean_pause_s(self) -> float:
        lo, hi = self.pause_min_s, self.pause_max_s
        return (hi - lo) / np.log(hi / lo) if hi > lo else lo

    @property
    def dit_s(self) -> float:
        return 1.2 / self.wpm


@dataclass
class Keying:
    envelope: np.ndarray  # float32 [n], 0..1 shaped
    gate: np.ndarray  # bool [n], unshaped key-down
    spans: list[tuple[str, int, int]] = field(default_factory=list)  # (char, start, end) samples; ' ' for gaps
    keydown_age: np.ndarray | None = None  # seconds since last key-down edge (for chirp)


def random_style(rng: np.random.Generator, wpm_range=(10.0, 40.0)) -> KeyerStyle:
    wpm = float(np.exp(rng.uniform(np.log(wpm_range[0]), np.log(wpm_range[1]))))
    keyer = rng.choice(["paddle", "paddle", "paddle", "bug", "straight", "cootie"], p=[0.3, 0.2, 0.1, 0.15, 0.2, 0.05])
    s = KeyerStyle(wpm=wpm, keyer=str(keyer))
    if keyer == "paddle":
        s.jitter = rng.uniform(0.0, 0.04)
        s.weight = rng.uniform(2.8, 3.4)
        s.char_gap = rng.uniform(2.6, 4.0)
        s.word_gap = rng.uniform(5.5, 9.0)
    elif keyer == "bug":
        s.jitter = rng.uniform(0.06, 0.18)
        s.weight = rng.uniform(2.8, 4.5)
        s.dit_ratio = rng.uniform(0.8, 1.3)
        s.char_gap = rng.uniform(2.5, 5.0)
        s.word_gap = rng.uniform(5.0, 11.0)
    else:  # straight / cootie
        s.jitter = rng.uniform(0.08, 0.28)
        s.weight = rng.uniform(2.4, 4.5)
        s.dit_ratio = rng.uniform(0.8, 1.4)
        s.element_gap = rng.uniform(0.7, 1.4)
        s.char_gap = rng.uniform(2.3, 5.5)
        s.word_gap = rng.uniform(5.0, 12.0)
        s.wpm = min(s.wpm, 28.0)
    # A word gap must stay clearly longer than a character gap, or the label's spaces contradict the
    # audio (straight keys drew char gaps up to 5.5 dits against word gaps from 5.0).
    s.word_gap = max(s.word_gap, 1.6 * s.char_gap)
    # No Farnsworth here: its stretched character gaps (~9 dits at 18/10 WPM) are longer than normal word gaps.
    # Slow senders and code practice (W1AW below 18 WPM) use it: scene.py's p_farnsworth (train.py
    # --farnsworth-prob) adds it to a share of targets, for the whole transmission or whole words.
    s.speed_drift = rng.uniform(0.0, 0.08) if keyer != "paddle" else rng.uniform(0.0, 0.02)
    s.rise_ms = float(np.exp(rng.uniform(np.log(0.3), np.log(10.0))))
    s.ramp = str(rng.choice(["cosine", "blackman_harris", "hard"], p=[0.6, 0.3, 0.1]))
    # Keying circuits turn on/off asymmetrically (QSK relays, keying transistors, PA bias)
    s.on_off_imbalance = float(np.clip(rng.normal(0, 0.1), -0.35, 0.35))
    return s


def _intervals(text: str, s: KeyerStyle, rng: np.random.Generator):
    """List of (is_mark, duration_s, index_of_char_in_text or None) intervals."""
    dit = s.dit_s
    if s.farnsworth_wpm and s.farnsworth_wpm < s.wpm:
        c, sp = s.wpm, s.farnsworth_wpm
        ta = (60.0 * c - 37.2 * sp) / (sp * c)
        fw_char, fw_word = 3.0 * ta / 19.0 / dit, 7.0 * ta / 19.0 / dit
    else:
        fw_char = fw_word = None

    n_el = sum(len(MORSE.get(ch, "")) + 1 for ch in text) + 1
    # Slow random walk of speed (operator speeds up / slows down)
    walk = np.cumsum(rng.normal(0, 1, n_el)) / np.sqrt(max(n_el, 1))
    speed = np.exp(s.speed_drift * walk * 2.0)
    k = 0

    imb = s.on_off_imbalance * dit

    def jit(manual: bool) -> float:
        if not manual or s.jitter <= 0:
            return 1.0
        return float(np.clip(np.exp(rng.normal(0, s.jitter)), 0.35, 2.5))

    auto_dit = s.keyer in ("paddle", "bug")
    auto_dah = s.keyer == "paddle"
    out = []
    words = text.split(" ")
    pos = 0  # index of character in `text`
    for wi, word in enumerate(words):
        fw = fw_char is not None and (s.farnsworth_word_prob >= 1.0 or
                                      (s.farnsworth_word_prob > 0 and rng.random() < s.farnsworth_word_prob))
        for ci, ch in enumerate(word):
            ci_text = pos + ci
            code = MORSE.get(ch)
            if code is None:
                continue
            for ei, el in enumerate(code):
                d = dit * speed[min(k, n_el - 1)]
                k += 1
                if el == ".":
                    out.append((True, d * s.dit_ratio * jit(not auto_dit) + imb, ci_text))
                else:
                    out.append((True, d * (s.weight + (s.dit_ratio - 1.0)) * jit(not auto_dah) + imb, ci_text))
                if ei < len(code) - 1:
                    gap = d * (s.element_gap - (s.dit_ratio - 1.0) * 0.5)
                    out.append((False, max(gap * jit(not auto_dit) - imb, 0.25 * d), None))
            if ci < len(word) - 1:
                g = fw_char if fw else s.char_gap
                out.append((False, max(dit * speed[min(k, n_el - 1)] * g * jit(True) - imb, 0.5 * dit), None))
        if wi < len(words) - 1:
            g = fw_word if fw else s.word_gap
            gap = max(dit * speed[min(k, n_el - 1)] * g * jit(True) - imb, 1.5 * dit)
            if s.pause_prob > 0 and rng.random() < s.pause_prob:
                gap += float(np.exp(rng.uniform(np.log(s.pause_min_s), np.log(s.pause_max_s))))
            out.append((False, gap, None))
        pos += len(word) + 1
    return out


def estimate_duration(text: str, s: KeyerStyle) -> float:
    units = 0.0
    for word in text.split(" "):
        for ch in word:
            code = MORSE.get(ch, "")
            units += sum(s.weight if e == "-" else 1.0 for e in code) + s.element_gap * max(len(code) - 1, 0) + s.char_gap
        units += s.word_gap - s.char_gap
    eff = s.farnsworth_wpm or s.wpm
    t = units * s.dit_s * (s.wpm / eff) ** 0.7
    if s.pause_prob > 0:  # the expected pause time over the word gaps
        t += text.count(" ") * s.pause_prob * s.mean_pause_s
    return t


def ramp_kernel(rise_s: float, fs: int, kind: str = "cosine") -> np.ndarray:
    """Smoothing kernel whose step response is the key edge (convolved with the gate)."""
    n = max(int(round(rise_s * fs)), 1)
    if n <= 1 or kind == "hard":
        return np.ones(1, np.float32)
    if kind == "blackman_harris":  # MorseRunner: integrated Blackman-Harris kernel
        x = np.arange(n) / n
        k = 0.35875 - 0.48829 * np.cos(2 * np.pi * x) + 0.14128 * np.cos(4 * np.pi * x) - 0.01168 * np.cos(6 * np.pi * x)
    else:
        k = np.hanning(n + 2)[1:-1]
    return (k / k.sum()).astype(np.float32)


def key_text(text: str, s: KeyerStyle, fs: int, rng: np.random.Generator, lead_s: float = 0.0, total_s: float | None = None) -> Keying:
    ivs = _intervals(text, s, rng)
    lead = int(round(lead_s * fs))
    bounds = []
    t = lead
    for mark, dur, ch in ivs:
        n = max(int(round(dur * fs)), 1)
        bounds.append((mark, t, t + n, ch))
        t += n
    n_total = int(round(total_s * fs)) if total_s else t + int(0.3 * fs)
    gate = np.zeros(n_total, bool)
    first: dict[int, int] = {}
    last_end: dict[int, int] = {}
    for mark, a, b, ci in bounds:
        if a >= n_total:
            break
        if mark:
            gate[a:min(b, n_total)] = True
            first.setdefault(ci, a)
            last_end[ci] = b
    spans = [(text[ci], first[ci], last_end[ci]) for ci in sorted(first)]
    env = np.convolve(gate.astype(np.float32), ramp_kernel(s.rise_ms * 1e-3, fs, s.ramp), mode="same")
    # Seconds since last key-down (for chirp), and inf when key up.
    idx = np.arange(n_total)
    rising = np.flatnonzero(np.diff(gate.astype(np.int8), prepend=0) == 1)
    last = np.full(n_total, -10**9)
    if rising.size:
        pos = np.searchsorted(rising, idx, side="right") - 1
        ok = pos >= 0
        last[ok] = rising[pos[ok]]
    age = (idx - last) / fs
    return Keying(envelope=np.clip(env, 0, 1), gate=gate, spans=spans, keydown_age=age.astype(np.float32))


def fit_text(text: str, s: KeyerStyle, max_s: float, rng: np.random.Generator | None = None, min_words: int = 1) -> str:
    """Trim words from the end (and randomly the start) so the keyed text fits `max_s`."""
    words = text.split()
    if rng is not None and len(words) > 3 and rng.random() < 0.5:
        words = words[rng.integers(0, len(words) // 2):]
    while len(words) > min_words and estimate_duration(" ".join(words), s) > max_s:
        words.pop()
    out = " ".join(words)
    while len(out) > 1 and estimate_duration(out, s) > max_s:
        out = out[:-1].rstrip()
    return out
