"""Random message text: callsigns, QSO / contest exchanges, code groups, plain language."""
from __future__ import annotations

import numpy as np

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"
ALNUM = LETTERS + DIGITS
ALL_SYMBOLS = ALNUM + ",./?"

PREFIXES = (
    "K W N AA AB AC AD AE AF AG AI AJ AK KA KB KC KD KE KF KG KI KJ KK KN KO WA WB WD "
    "VE VA VK ZL JA JH JR JE G M 2E GM GW EI F DL DK DJ DO DA ON PA OZ SM LA OH ES YL LY SP OK OM HA "
    "YO LZ SV 9A S5 OE HB9 I IK IZ EA EB EC CT CU EA8 UA RA RU RV R UR UT US EU EW 4X 5B "
    "ZS PY PU LU CE CX HK YV XE CO KP4 KH6 KL7 VU BY BG BA HL DS VR2 9V YB DU A6 A7 HZ"
).split()
SUFFIX_PORTABLE = ["/P", "/M", "/QRP", "/MM", "/1", "/2", "/3", "/4", "/5"]

WORDS = (
    "CQ DE K KN SK BK AR TU 73 88 GM GA GE GN UR RST 599 5NN 579 559 449 339 NAME QTH RIG ANT PWR WX "
    "HR ES FB OM YL XYL QSL QRZ QRL QRM QRN QSB QSY QRS QRQ QRT QRV QRX QSO QTH TNX TKS PSE AGN HW CPY "
    "SOLID RPT FER THE AND IS IN TO OF WITH ON AT VERY GOOD NICE SIGNAL TODAY CONDX BAND WIND RAIN "
    "SUNNY CLOUDY COLD WARM HOT DIPOLE YAGI VERTICAL LOOP BEAM WATTS TEST CONTEST POTA SOTA IOTA WWFF "
    "MY YOUR NAME HERE THERE ALSO HOPE CU AGN SOON BEST REGARDS DX UP DOWN LISTENING QRP KEY BUG "
    "PADDLE STRAIGHT YEARS AGE OLD NEW FIRST TIME WORKED STATION ANTENNA TOWER FEET METERS MILES KM "
    "NR TOWN CITY NEAR NORTH SOUTH EAST WEST HAPPY MERRY XMAS NEW YEAR"
).split()

NAMES = "JOHN BOB BILL JIM TOM MIKE DAVE STEVE PAUL PETER JAN HANS KARL VOJTECH PAVEL IVAN YURI TARO KEN ANA MARIA ED AL JOE".split()


def callsign(rng: np.random.Generator) -> str:
    p = PREFIXES[rng.integers(len(PREFIXES))]
    if not p[-1].isdigit():
        p += DIGITS[rng.integers(10)]
    s = "".join(LETTERS[i] for i in rng.integers(0, 26, rng.integers(1, 4)))
    c = p + s
    r = rng.random()
    if r < 0.06:
        c += SUFFIX_PORTABLE[rng.integers(len(SUFFIX_PORTABLE))]
    elif r < 0.09:
        c = PREFIXES[rng.integers(len(PREFIXES))] + "/" + c
    return c


def _rst(rng):
    return rng.choice(["599", "5NN", "579", "589", "559", "449", "339", "57N", "56N"])


def qso_text(rng: np.random.Generator) -> str:
    a, b = callsign(rng), callsign(rng)
    t = rng.integers(9)
    if t == 0:
        return f"CQ CQ CQ DE {a} {a} K"
    if t == 1:
        return f"{b} DE {a} TU UR {_rst(rng)} {_rst(rng)} NAME {rng.choice(NAMES)} QTH {rng.choice(WORDS)} HW? {b} DE {a} KN"
    if t == 2:
        return f"{b} {_rst(rng)} {rng.integers(1, 2000):03d}"
    if t == 3:
        return f"TEST {a} {a}"
    if t == 4:
        return f"{a} {_rst(rng)} {rng.integers(1, 40)}"
    if t == 5:
        return f"R TNX FER QSO {rng.choice(NAMES)} 73 ES GL {b} DE {a} SK"
    if t == 6:
        return f"CQ POTA DE {a} {a} K" if rng.random() < 0.5 else f"QRZ? DE {a}"
    if t == 7:
        return f"{b} DE {a} RIG HR IS {rng.integers(5, 1000)} W ANT {rng.choice(['DIPOLE', 'YAGI', 'VERTICAL', 'LOOP'])} WX {rng.choice(['SUNNY', 'RAIN', 'COLD', 'WARM'])}"
    return f"{a} {b}"


def code_groups(rng: np.random.Generator, n_groups: int = 12, alphabet: str = ALL_SYMBOLS, size: int = 5) -> str:
    return " ".join("".join(alphabet[i] for i in rng.integers(0, len(alphabet), size)) for _ in range(n_groups))


def plain_words(rng: np.random.Generator, n: int = 15) -> str:
    return " ".join(WORDS[i] for i in rng.integers(0, len(WORDS), n))


# Character frequencies and word-length distribution measured by VE3NEA from CW Skimmer
# decodes of real HF traffic (VE3NEA/DeepCW data_generation.ipynb). '=' omitted (not in our alphabet).
SKIMMER_CHAR_FREQ = {
    "1": 13, "2": 14, "3": 33, "4": 43, "5": 41, "6": 8, "7": 14, "8": 10, "9": 14, "0": 11,
    "A": 127, "B": 62, "C": 69, "D": 84, "E": 321, "F": 55, "G": 43, "H": 68, "I": 130, "J": 8,
    "K": 117, "L": 100, "M": 76, "N": 168, "O": 126, "P": 57, "Q": 68, "R": 95, "S": 159, "T": 236,
    "U": 61, "V": 23, "W": 95, "X": 16, "Y": 40, "Z": 12, "/": 19, ".": 12, ",": 9, "?": 16,
}
SKIMMER_WORD_LEN = [0.0, 0.1672, 0.2569, 0.1939, 0.1745, 0.0921, 0.025, 0.008, 0.006, 0.004,
                    0.003, 0.003, 0.002, 0.002, 0.002, 0.001, 0.001]
_SK_CHARS = list(SKIMMER_CHAR_FREQ)
_SK_P = np.array(list(SKIMMER_CHAR_FREQ.values()), float)
_SK_P /= _SK_P.sum()
_SK_WL = np.array(SKIMMER_WORD_LEN) / sum(SKIMMER_WORD_LEN)


def skimmer_text(rng: np.random.Generator, n_words: int = 30) -> str:
    """Random text with the character / word-length statistics of real HF CW traffic."""
    lens = rng.choice(len(_SK_WL), n_words, p=_SK_WL)
    return " ".join("".join(rng.choice(_SK_CHARS, int(L), p=_SK_P)) for L in lens if L > 0)


def _contest_msgs(rng: np.random.Generator) -> list[str]:
    """The exchange pieces of one run/pile-up context (contest_text's draws, in its order)."""
    me, dx = callsign(rng), callsign(rng)
    nr = int(rng.integers(1, 3000))
    nr_s = f"{nr:03d}"
    if rng.random() < 0.3:  # cut numbers: 0->T, 9->N, 1->A
        nr_s = nr_s.replace("0", "T").replace("9", "N") if rng.random() < 0.7 else nr_s.replace("1", "A")
    rst = "5NN" if rng.random() < 0.8 else _rst(rng)
    lid = rng.random() < 0.1
    return [
        f"CQ TEST {me} {me}", f"{me} TEST", f"CQ {me}", f"{dx}", f"{dx} {dx}",
        f"{dx} {rst} {nr_s}", f"TU {rst} {nr_s}", f"R {rst} {nr_s}", f"TU {me}", f"TU",
        f"{dx[:3]}?" if lid else f"{dx}?", "AGN", "NR?", "?", "QRL?", f"QSY", f"DE {dx}",
        f"{rst} {nr_s} {nr_s}" if lid else f"{rst} {nr_s}",
    ]


def contest_text(rng: np.random.Generator) -> str:
    """MorseRunner-style run/pile-up exchanges (CQ WW / WPX style, LIDs included)."""
    msgs = _contest_msgs(rng)
    return " ".join(str(rng.choice(msgs)) for _ in range(10))


SHORT_ACKS = ["TU", "R", "R R", "73", "TU 73", "EE", "QRZ?", "AGN", "5NN", "599", "CFM", "TNX", "K", "BK", "GL", "?"]


def short_message(rng: np.random.Generator) -> str:
    """One short transmission: 1-3 contest exchange pieces or acknowledgements (csim's short_message)."""
    msgs = _contest_msgs(rng)
    u = rng.random()
    n = 1 if u < 0.7 else (2 if u < 0.92 else 3)
    return " ".join(str(rng.choice(SHORT_ACKS)) if rng.random() < 0.3 else str(rng.choice(msgs)) for _ in range(n))


def random_message(rng: np.random.Generator) -> str:
    """Mixture of styles; long enough to be trimmed to a window by the caller."""
    r = rng.random()
    if r < 0.25:
        return " ".join(qso_text(rng) for _ in range(4))
    if r < 0.40:
        return contest_text(rng)
    if r < 0.55:
        return skimmer_text(rng, 30)
    if r < 0.65:
        return plain_words(rng, 30)
    if r < 0.80:
        alpha = rng.choice([ALL_SYMBOLS, LETTERS, DIGITS, ALNUM])
        return code_groups(rng, 15, alpha, int(rng.integers(1, 7)))
    # Mixed callsigns and numbers (contest-like, hard for language priors)
    return " ".join(callsign(rng) if rng.random() < 0.6 else str(rng.integers(1, 99999)) for _ in range(15))
