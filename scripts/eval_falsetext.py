"""False text: what each decoder prints when there is no signal at all (characters per hour of input).

    python -I scripts/eval_falsetext.py --out runs/falsetext/v1
    python -I scripts/eval_falsetext.py --summary runs/falsetext/v1/decodes.jsonl

Segments of 40 s, decoded exactly as scripts/eval_offair.py decodes a clip (pitch = the strongest peak in
400-1000 Hz, which in noise is a random one; our models through decode_wav's front end and e04's stitcher, the
foreign decoders through their adapters):
- awgn450:  white noise through the clips' receiver filter (450 Hz around a 700 Hz tone), as cw-morse1 renders;
- awgnwide: flat white noise 0-4 kHz (an SSB-width receiver);
- sim:      the simulator's no-target scenes (ground truth: nothing sent), each with one noise kind: none (AWGN
            through a random receiver filter, half with AGC), impulses (QRN crashes, crackle), carriers, SSB splatter,
            RTTY/FT8, radar, power-line noise; rendered at 3200 Hz around 800 Hz, resampled to 8 kHz;
- real:     receiver noise from cw-morse1's held-out IQ masters (HDSDR 14046 kHz 2026-12-06, KC2LRC 2017-08-21):
            frequency slots where the dataset found no candidate signal window (any status) within +-400 Hz during
            the segment +-5 s, rendered like the clips (complex shift, |f| < 225 Hz, tone 700 Hz, 8 kHz).
- noiserec: cw-morse1's three receiver-noise recordings (20 m day, 20 m night, 40 m day; 8 kHz, published as
            noise beds), cut into 40 s segments.
Weak signals the dataset's detector missed can remain in "real" slots, so real counts are an upper bound; the
summary also reports them without segments where two decoders print the same 3 characters (likely a real signal).

Main metric (user decision 2026-12-24): false call-shaped strings and exchange tokens per hour (CALL_RE, EXCH_RE),
then characters per hour and the share of segments with any output.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import re
import collections
import glob
import json
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import decode_wav as dw  # noqa: E402
import eval_offair as eo  # noqa: E402
from subnoise.eval.decoder import over_mag, WIDE, Decoder  # noqa: E402
from subnoise.features import stft_complex  # noqa: E402

CW = Path("/mnt/data/subnoise/cw-morse1")
MASTERS = {"HDSDR_20261206_170425Z_14046kHz_RF.wav": "0cc40ca0a4a8", "kc2lrc-20170821.wav": "f193b685c834"}
FS = 8000
CALL_RE = re.compile(r"^(?:[A-Z0-9]{1,4}/)?(?:[A-Z]{1,2}|[A-Z][0-9]|[0-9][A-Z])[0-9]{1,4}[A-Z]{1,4}(?:/[A-Z0-9]{1,4})?$")
EXCH_RE = re.compile(r"^(?:5NN[0-9]*|599[0-9]*|[0-9]{2,4})$")      # reports, zones, serials
NOISE_RECS = ["5a66a1107a3b/noise_20m_day.wav", "4d52568e9db5/noise_20m_night.wav", "bfd8517f50d2/noise_40m_day.wav"]
SIM_KINDS = ("none", "impulses", "carrier", "ssb", "fsk", "radar", "powerline")
SEG = 40.0
DEFAULT_MODELS = ["e04=onnx:ref/deepcw-engine/model_narrow.onnx", "run5a=checkpoints/run5a/best.pt",
                  "run8=checkpoints/run8/best.pt", "cwformer=cwformer:",
                  "deepcw_std=deepcw:ref/deepcw-engine/model.onnx",
                  "deepcw_v1=deepcw:/mnt/data/subnoise/models/deepcw-v1/model.onnx:native",
                  "deepcw_app=deepcwapp:ref/deepcw-engine/model.onnx", "deepfist=deepfist::live",
                  "morseformer=morseformer::contest"]


class IQMaster:
    """int16 stereo I/Q WAV (RIFF chunks walked to 'data'); x = I + jQ, RF = centre + f."""

    def __init__(self, recording: str):
        self.path = CW / "originals" / MASTERS[recording] / recording
        db = sqlite3.connect(f"file:{CW / 'annotations.sqlite'}?mode=ro", uri=True)
        self.fs, self.centre, self.frames = db.execute(
            "select sample_rate, center_hz, frames from recordings where recording=?", (recording,)).fetchone()
        with open(self.path, "rb") as f:
            b = f.read(8192)
        i = 12
        while b[i:i + 4] != b"data":
            i += 8 + struct.unpack("<I", b[i + 4:i + 8])[0]
            i += i & 1
        self.data = i + 8

    def render(self, rf: float, t0: float, dur: float, tone: float = 700.0, half_bw: float = 225.0) -> np.ndarray:
        n = int(dur * self.fs)
        raw = np.fromfile(self.path, "<i2", count=2 * n, offset=self.data + 4 * int(t0 * self.fs))
        x = (raw[0::2] + 1j * raw[1::2]).astype(np.complex128)
        X = np.fft.fft(x * np.exp(-2j * np.pi * (rf - self.centre) * np.arange(len(x)) / self.fs))
        f = np.fft.fftfreq(len(x), 1 / self.fs)
        m = int(round(len(x) * FS / self.fs))
        Y = np.zeros(m, complex)
        keep = np.abs(f) < half_bw
        Y[np.round(f[keep] * m / FS).astype(int) % m] = X[keep]
        z = np.fft.ifft(Y)
        y = np.real(z * np.exp(2j * np.pi * tone * np.arange(m) / FS))
        return (0.05 * y / (np.sqrt(np.mean(y ** 2)) + 1e-12)).astype(np.float32)


def empty_slots(recording: str, master: IQMaster, n: int, rng) -> list[tuple[float, float]]:
    import pyarrow.parquet as pq
    w = []
    for f in sorted(glob.glob(str(CW / "windows" / "*" / "*.parquet"))):
        t = pq.read_table(f, columns=["recording", "rf_hz", "start_s", "end_s"]).to_pylist()
        w += [r for r in t if r["recording"] == recording and r["rf_hz"]]
    rf = np.array([r["rf_hz"] for r in w]); s = np.array([r["start_s"] for r in w]); e = np.array([r["end_s"] for r in w])
    dur = master.frames / master.fs
    span = 0.45 * master.fs
    out, tries = [], 0
    while len(out) < n and tries < 20000:
        tries += 1
        f0 = master.centre + rng.uniform(-span, span)
        t0 = float(rng.uniform(5, dur - SEG - 5))
        busy = (np.abs(rf - f0) < 400) & (s < t0 + SEG + 5) & (e > t0 - 5)
        if not busy.any() and all(abs(f0 - a) > 1000 or abs(t0 - b) > SEG for a, b in out):
            out.append((float(f0), t0))
    return out


def sim_segment(kind: str, rng) -> np.ndarray:
    """A no-target scene of the simulator with one noise kind (ranges as in random_scene_config), 8 kHz."""
    from subnoise.eval.external import resample_fft
    from subnoise.sim.scene import NoiseConfig, SceneConfig, benign_receiver, render_scene
    nc = NoiseConfig()
    if kind == "impulses":
        if rng.random() < 0.7:
            nc.qrn_rate_hz = float(np.exp(rng.uniform(np.log(0.1), np.log(8))))
            nc.qrn_level_db = float(rng.uniform(5, 35))
        if nc.qrn_rate_hz == 0 or rng.random() < 0.3:
            nc.crackle_prob = float(np.exp(rng.uniform(np.log(1e-4), np.log(1e-2))))
            nc.crackle_level_db = float(rng.uniform(5, 25))
    elif kind == "carrier":
        nc.carriers.append((float(800 + rng.uniform(-300, 300)), float(rng.uniform(0, 35))))
    elif kind == "ssb":
        nc.ssb.append((float(rng.uniform(300, 1500)), float(rng.uniform(-5, 20))))
    elif kind == "fsk":
        nc.fsk.append((float(rng.uniform(300, 1400)), float(rng.uniform(0, 25)), str(rng.choice(["rtty", "ft8"]))))
    elif kind == "radar":
        nc.radar_db = float(rng.uniform(0, 20))
    elif kind == "powerline":
        nc.powerline_db = float(rng.uniform(0, 20))
    cfg = SceneConfig(duration_s=SEG, target=None, noise=nc, receiver=benign_receiver(rng, 800.0, p_agc=0.5))
    a = render_scene(cfg, rng).audio[0]
    y = resample_fft(a.astype(np.float32), cfg.fs, FS)
    return (0.05 * y / (np.sqrt(np.mean(y ** 2)) + 1e-12)).astype(np.float32)


def segments(n_real: int, n_awgn: int, seed: int = 1, n_sim: int = 0, noiserec: bool = False):
    rng = np.random.default_rng(seed)
    if noiserec:
        import wave
        for rel in NOISE_RECS:
            with wave.open(str(CW / "originals" / rel)) as w:
                assert w.getframerate() == FS and w.getnchannels() == 1
                x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
            n = int(SEG * FS)
            for k in range(len(x) // n):
                seg = x[k * n:(k + 1) * n]
                yield f"noiserec-{Path(rel).stem}-{k}", "noiserec", (0.05 * seg / (seg.std() + 1e-12)).astype(np.float32)
    srng = np.random.default_rng(seed + 1000)
    for i in range(n_sim):
        kind = SIM_KINDS[i % len(SIM_KINDS)]
        yield f"sim-{kind}-{i}", "sim", sim_segment(kind, srng)
    t = np.arange(int(SEG * FS)) / FS
    for i in range(n_awgn):
        z = rng.normal(size=len(t)) + 1j * rng.normal(size=len(t))
        Z = np.fft.fft(z); f = np.fft.fftfreq(len(z), 1 / FS); Z[np.abs(f) >= 225] = 0
        y = np.real(np.fft.ifft(Z) * np.exp(2j * np.pi * 700 * t))
        yield f"awgn450-{i}", "awgn450", (0.05 * y / y.std()).astype(np.float32)
        yield f"awgnwide-{i}", "awgnwide", (0.05 * rng.normal(size=len(t))).astype(np.float32)
    for rec in MASTERS:
        m = IQMaster(rec)
        for f0, t0 in empty_slots(rec, m, n_real, rng):
            yield f"real-{rec[:5]}-{f0:.0f}-{t0:.0f}", "real", m.render(f0, t0, SEG)


def check_direction(n: int = 5):
    """Render verified test clips from their master at rf_hz and at the mirror frequency; the clip's tone must be
    present at rf_hz only (I + jQ, RF = centre + f)."""
    db = sqlite3.connect(f"file:{CW / 'annotations.sqlite'}?mode=ro", uri=True)
    for rec in MASTERS:
        m = IQMaster(rec)
        rows = db.execute("select start_s, end_s, rf_hz, snr_250hz_db, text from clips where recording=? and "
                          "verified=1 and rf_hz is not null and snr_250hz_db > 15 order by random() limit ?",
                          (rec, n)).fetchall()
        for s, e, rf, snr, text in rows:
            pw = []
            for f0 in (rf, 2 * m.centre - rf):
                y = m.render(f0, s - 1, e - s + 2) if s > 1 else m.render(f0, s, e - s)
                pw.append(np.percentile(np.abs(y), 99) / (np.median(np.abs(y)) + 1e-9))
            print(f"{rec[:12]} {text!r:12} snr {snr:4.1f}: peak/median at rf {pw[0]:.1f}, mirror {pw[1]:.1f}")


def run(a):
    import torch
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    decs = eo.load_models(a.models)
    path = Path(a.out) / "decodes.jsonl"
    done = {json.loads(l)["seg"] for l in open(path)} if path.exists() else set()
    t0 = time.time()
    with open(path, "a") as fo:
        for k, (sid, kind, x) in enumerate(segments(a.real, a.awgn, n_sim=a.sim, noiserec=a.noiserec)):
            if sid in done:
                continue
            pk = dw.spectrum_peaks(x, FS, 400, 1000, 1)
            pitch = pk[0][0] if pk else 700.0
            y_t = dw.to_tile_rate(x, FS, pitch)
            z = stft_complex(y_t, WIDE)
            mag = np.abs(z).astype(np.float32)
            hyp = {}
            for name, d in decs.items():
                if isinstance(d, Decoder):
                    hyp[name] = "".join(t for _, t in d.decode_timed(z if d.wants_complex else (over_mag(y_t, d.short_win) if getattr(d, "short_win", 0) else mag)))
                else:
                    hyp[name] = d.decode(x, FS, pitch)
            fo.write(json.dumps({"seg": sid, "kind": kind, "seconds": SEG, "pitch": round(pitch, 1), "hyp": hyp}) + "\n")
            fo.flush()
            print(f"{k + 1} segments, {time.time() - t0:.0f} s", flush=True)
    summary(path, Path(a.out) / "summary.md")


def shaped(text: str) -> tuple[int, int, int]:
    """(characters, call-shaped tokens, exchange tokens) of a normalised output."""
    toks = eo.norm(text).split()
    return (sum(map(len, toks)), sum(bool(CALL_RE.match(t)) for t in toks), sum(bool(EXCH_RE.match(t)) for t in toks))


def flagged(hyp: dict) -> bool:
    """Two decoders print the same 3 characters: probably a real (unlabelled) signal."""
    outs = [eo.norm(h).replace(" ", "") for h in hyp.values()]
    for i, a in enumerate(outs):
        grams = {a[k:k + 3] for k in range(len(a) - 2)}
        if grams and any(any(g in b for g in grams) for b in outs[i + 1:]):
            return True
    return False


def summary(path, out_md=None):
    rows = [json.loads(l) for l in open(path)]
    models = list(rows[0]["hyp"]) if rows else []
    sec, nseg = collections.Counter(), collections.Counter()
    tot = collections.defaultdict(lambda: np.zeros(4))
    for r in rows:
        groups = [r["kind"], "all"]
        if r["kind"] == "real" and not flagged(r["hyp"]):
            groups.append("real-unflagged")
        for g in groups:
            sec[g] += r["seconds"]; nseg[g] += 1
            for m in models:
                c, calls, ex = shaped(r["hyp"][m])
                tot[(g, m)] += (calls, ex, c, c > 0)
    kinds = [k for k in ("sim", "noiserec", "awgn450", "awgnwide", "real", "real-unflagged", "all") if sec[k]]
    lines = [f"# False text on no-signal audio ({path})\n",
             "Per hour of input: call-shaped strings / exchange tokens (5NN, 599, 2-4 digits) / characters; "
             "share of 40 s segments with any output\n",
             "| source | hours | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for k in kinds:
        h = sec[k] / 3600
        lines.append(f"| {k} | {h:.2f} | " + " | ".join(
            f"{tot[(k, m)][0] / h:.1f} / {tot[(k, m)][1] / h:.1f} / {tot[(k, m)][2] / h:.0f}; "
            f"{100 * tot[(k, m)][3] / nseg[k]:.0f} %" for m in models) + " |")
    text = "\n".join(lines)
    print(text)
    if out_md:
        Path(out_md).write_text(text + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--real", type=int, default=24, help="empty slots per IQ master")
    ap.add_argument("--awgn", type=int, default=8, help="segments of each white-noise kind")
    ap.add_argument("--noiserec", action="store_true", help="add cw-morse1's three receiver-noise recordings")
    ap.add_argument("--sim", type=int, default=0, help="simulator no-target segments (noise kinds in turn)")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default="runs/falsetext/v1")
    ap.add_argument("--summary")
    ap.add_argument("--check-direction", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary(a.summary)
    elif a.check_direction:
        check_direction()
    else:
        run(a)


if __name__ == "__main__":
    main()
