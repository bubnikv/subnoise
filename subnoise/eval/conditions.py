"""The cw_bench condition grid of SDRIAK's compare.py (engine/experiments/cw_bench/compare.py), for the
groups this Python bench can render. Labels match the baseline CSV
(engine/experiments/cw_bench/baselines/deepcw_vs_v3_points.csv) so results compare cell by cell.

"pauses" (not in cw_bench): every third word gap followed by a pause of 1-8 s, the text keeping one space;
it measures lost word spaces across pauses (and, at 12 WPM, the word-gap rule's spurious spaces).

"short" (not in cw_bench): one short transmission alone in noise, no VVV (an acknowledgement such as
"TU" or "5NN", a callsign, or a callsign + "5NN" + serial) at 12/25/35 WPM, 3 s of noise before and 8 s
after; the CSV's full_errors column (strict, whole-over Levenshtein) also counts false text in the noise.

"phase" (not in cw_bench): phase stresses a coherent decoder must survive and a magnitude one barely sees, at
12 and 25 WPM: steady (the reference), an oscillator restarting with a random phase at each key-down, frequency
random walks of 1 and 3 Hz (SD after 1 s), a 6 Hz frequency step mid-over.

"selectivity" (not in cw_bench): a second CW station (20 WPM, its own text) 10-50 Hz above a 25 WPM target, at
the same level and 6 dB stronger; the decoder's channel is centred on the target (fixed line bin), as a skimmer
gives each signal its own.

"diversity" (not in cw_bench; not in the default groups): two antennas (independent noise, fading correlated
0.3, a fixed relative phase), SNR500 per antenna; eval_bench --combine chooses how a one-antenna model reads
them: antenna 1 only, the power sum, or the oracle (maximal-ratio combining with the true gains, the ceiling
of coherent combining).

Not here yet: impulse, interference, impulse_repair and the false-text hours (they need the impulse
and other-station generators), position / position_flat (they need the channelizer's passband).
"""
from __future__ import annotations

from .overs import Condition


def frange(a: float, b: float, step: float) -> list[float]:
    out, x = [], a
    while x <= b + 1e-9:
        out.append(round(x, 2))
        x += step
    return out


SNR_AWGN = frange(-12, 20, 1)
SNR_FADE = frange(-9, 30, 1.5)
SNR_MID = frange(-9, 20, 1)

TEXTS = [("letters", "letter groups 2–6"), ("random", "alphanumeric groups 2–6"), ("qso", "ham exchanges"),
         ("payload", "words and calls (default)")]


def conditions() -> list[Condition]:
    c: list[Condition] = []
    for w in (10, 12, 15, 18, 22, 25, 30, 35, 40, 45):
        c.append(Condition("speed", f"{w} WPM", wpm=w, snrs=SNR_AWGN))
    for j in (0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3):
        c.append(Condition("jitter", f"±{j * 100:.0f} %", jitter=j, snrs=SNR_AWGN))
    for f in ("none", "itu:good", "itu:moderate", "itu:poor", "itu:lowlat", "itu:highlat", "itu:highlat-poor",
              "flat:0.1", "flat:0.3", "flat:1", "flat:3", "flat:10"):
        c.append(Condition("fading", f, fade=f, snrs=SNR_FADE))
    for w in (12, 35):
        for f in ("itu:poor", "flat:1", "flat:3"):
            c.append(Condition("fading_speed", f"{f}, {w} WPM", wpm=w, fade=f, snrs=SNR_FADE))
    for off in (0, 15, 30, 45, 60):
        c.append(Condition("offset", f"{off} Hz", offset_hz=off, snrs=SNR_MID, overs_scale=0.6))
    c += [
        Condition("keying", "none", snrs=SNR_MID, overs_scale=0.6),
        Condition("keying", "drift 0.5 Hz/s", drift_hz_s=0.5, snrs=SNR_MID, overs_scale=0.6),
        Condition("keying", "drift 1 Hz/s", drift_hz_s=1.0, snrs=SNR_MID, overs_scale=0.6),
        Condition("keying", "drift 2 Hz/s", drift_hz_s=2.0, snrs=SNR_MID, overs_scale=0.6),
        Condition("keying", "chirp 10 Hz, 20 ms", chirp=(10.0, 20.0), snrs=SNR_MID, overs_scale=0.6),
        Condition("keying", "chirp 30 Hz, 10 ms", chirp=(30.0, 10.0), snrs=SNR_MID, overs_scale=0.6),
        Condition("keying", "18 → 30 WPM", wpm=18, wpm_step=30, snrs=SNR_MID, overs_scale=0.6),
        Condition("keying", "30 → 18 WPM", wpm=30, wpm_step=18, snrs=SNR_MID, overs_scale=0.6),
    ]
    for text, tname in TEXTS:
        for fade, fname in (("none", "AWGN"), ("itu:poor", "ITU poor"), ("flat:3", "flat 3 Hz")):
            c.append(Condition("text", f"{tname}, {fname}", text=text, fade=fade,
                               snrs=SNR_AWGN if fade == "none" else SNR_FADE))
        for w in (12, 35):
            c.append(Condition("text_speed", f"{tname}, {w} WPM", wpm=w, text=text, snrs=SNR_AWGN,
                               overs_scale=0.6))
    for w in (12, 25):
        for p in (0, 1, 2, 3, 5, 8):
            c.append(Condition("pauses", f"{w} WPM, pause {p} s", wpm=w, pause_s=float(p), snrs=SNR_MID,
                               overs_scale=0.6))
    for text, tname in (("ack", "TU/5NN/R"), ("call", "callsign"), ("call_nr", "call 5NN nr")):
        for w in (12, 25, 35):
            c.append(Condition("short", f"{tname}, {w} WPM", wpm=w, text=text, vvv=False, lead_s=3.0,
                               snrs=SNR_AWGN, overs_scale=2.0))
    for w in (12, 25):
        for label, kw in (("steady", {}), ("osc restart", {"phase_reset": True}), ("FM walk 1 Hz", {"fm_walk_hz": 1.0}),
                          ("FM walk 3 Hz", {"fm_walk_hz": 3.0}), ("step 6 Hz", {"freq_step_hz": 6.0})):
            c.append(Condition("phase", f"{w} WPM, {label}", wpm=w, snrs=SNR_MID, overs_scale=0.6, **kw))
    for off in (10, 20, 30, 50):
        for db in (0, 6):
            c.append(Condition("selectivity", f"+{off} Hz, {db:+d} dB", wpm=25, offset_hz=0.0, fixed_bin=5,
                               qrm_offset_hz=float(off), qrm_db=float(db), snrs=SNR_MID, overs_scale=0.6))
    for w, fade, lab in ((25, "none", "steady"), (25, "flat:1", "flat 1 Hz"), (25, "itu:poor", "ITU poor"),
                         (25, "flat:3", "flat 3 Hz"), (12, "none", "steady"), (12, "flat:1", "flat 1 Hz")):
        c.append(Condition("diversity", f"{w} WPM, {lab}", wpm=w, fade=fade, n_ant=2,
                           snrs=SNR_AWGN if fade == "none" else SNR_FADE, overs_scale=0.6))
    # Added 2026-12-25 (not in the default groups; appended, so earlier conditions keep their indices):
    for wpm, eff, alt in ((18, 10, False), (18, 6, False), (20, 13, False), (15, 8, False), (18, 8, True)):
        c.append(Condition("farnsworth", f"{wpm}/{eff} WPM{', every other word' if alt else ''}", wpm=wpm,
                           farnsworth_wpm=float(eff), fw_alternate=alt, snrs=SNR_AWGN, overs_scale=0.6))
    for rate in (0.5, 2.0, 8.0):
        for db in (15.0, 25.0):
            c.append(Condition("qrn", f"{rate:g} crashes/s, {db:g} dB", qrn_rate_hz=rate, qrn_db=db, snrs=SNR_AWGN,
                               overs_scale=0.6))
    for lab, pile in (("2 callers, -6/-3 dB at +40/-60 Hz", ((40.0, -6.0), (-60.0, -3.0))),
                      ("4 callers, 0..-6 dB within 90 Hz", ((25.0, 0.0), (-35.0, -3.0), (70.0, -6.0), (-90.0, 0.0))),
                      ("zero-beat caller -10 dB at +12 Hz", ((12.0, -10.0),)),
                      ("2 louder callers +6 dB at +-30 Hz", ((30.0, 6.0), (-30.0, 6.0)))):
        c.append(Condition("pileup", lab, wpm=25, offset_hz=0.0, fixed_bin=5, pileup=pile, snrs=SNR_MID,
                           overs_scale=0.6))
    return c


ALL_GROUPS_EXTRA = ["diversity", "farnsworth", "qrn", "pileup"]   # selectable, not run by default
GROUPS = ["speed", "jitter", "fading", "fading_speed", "offset", "keying", "text", "text_speed", "pauses",
          "short", "phase", "selectivity"]
