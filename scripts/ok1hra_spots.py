"""Real weak-signal test set from OK1HRA's CQ WW 2026 IQ: CW Skimmer's spots on the same receiver, as audio snippets.

    python -I scripts/ok1hra_spots.py extract --per-piece 60 --out /mnt/data/subnoise/derived/ok1hra_spots_v1
    python -I scripts/ok1hra_spots.py eval --data /mnt/data/subnoise/derived/ok1hra_spots_v1 --out runs/ok1hra/v1 \
        --models e04=onnx:ref/deepcw-engine/model_narrow.onnx run8=checkpoints/run8/best.pt cwformer=cwformer:

extract: for every downloaded 96 kHz cf32 piece (iq-2026-11-28-cqww-cw/*.cf32 with its .meta), the spots of CW
Skimmer Server on the same antenna and receiver (remote-*.log, "DX de OK1HRA-#") inside the piece's band and time,
sampled stratified by SNR; for each spot the 22 s before it (+2 s after), the line refined to the strongest peak
within +-100 Hz of the spot's 0.1 kHz frequency, rendered as cw-morse1 renders its clips (complex shift, |f| < 225
Hz, tone 700 Hz, 8 kHz). Also recorded: did IonoSpotter (local-*.log) and RBN spot the same call on that band within
+-90 s. The label is only the callsign (CW Skimmer's reading, itself occasionally wrong).

eval: decode every snippet with each model; score whether the call appears exactly as a token (recall), busts (a
token within one edit of the call but not equal), by CW Skimmer's SNR (its own scale, not our 500 Hz reference).
Local data (owner's recordings and logs): local evaluation only, never committed.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import collections
import glob
import json
import re
import functools
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OK = Path("/mnt/data/subnoise/ok1hra")
IQ = OK / "iq-2026-11-28-cqww-cw"
LOGS = OK / "iq-2026-11-28-cqww-cw-decoders"
FS_OUT = 8000
SPOT_RE = re.compile(r"^(\S+)\tDX de (\S+):\s+([\d.]+)\s+(\S+)\s+(?:CW\s+)?(-?\d+) dB\s+(\d+) WPM\s*(\S*)")
BANDS = {"160m": (1800, 2000), "80m": (3500, 3800), "40m": (7000, 7300), "20m": (14000, 14350),
         "15m": (21000, 21450), "10m": (28000, 29700)}


def ts(s: str) -> float:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def read_spots(path: Path, t0: float, t1: float, spotter_prefix: str | None = None):
    out = []
    # ISO UTC stamps compare as strings: lines outside [t0, t1] are skipped before the regex and strptime
    lo = datetime.fromtimestamp(np.floor(t0), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hi = datetime.fromtimestamp(np.ceil(t1), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(path, errors="ignore") as f:
        for line in f:
            if not lo <= line[:20] <= hi:
                continue
            m = SPOT_RE.match(line)
            if not m:
                continue
            t = ts(m.group(1))
            if t < t0 or t > t1:
                continue
            if spotter_prefix and not m.group(2).startswith(spotter_prefix):
                continue
            out.append(dict(t=t, spotter=m.group(2), khz=float(m.group(3)), call=m.group(4), snr=int(m.group(5)),
                            wpm=int(m.group(6)), cq=m.group(7) == "CQ"))
    return out


# The three telnet feeds (local / remote = CW Skimmer / rbn) cover 2026-11-23 22:21Z to 11-30 01:06Z only.
FEEDS = (datetime(2026, 11, 23, 22, 21, 35, tzinfo=timezone.utc).timestamp(),
         datetime(2026, 11, 30, 1, 6, tzinfo=timezone.utc).timestamp())
RBN_ZIP = Path("/mnt/data/subnoise/rbn/zip")      # the public RBN archive, one zipped CSV per UTC day


def find_piece(name: str) -> Path:
    """An IQ piece by file name: the CQ WW set first, then every other OK1HRA iq-* set."""
    if (IQ / (name + ".meta")).exists():
        return IQ / name
    hits = sorted(OK.glob(f"iq-*/{name}.meta"))
    return hits[0].with_suffix("") if hits else IQ / name


@functools.lru_cache(maxsize=8)
def _rbn_day(day: str, lo: float, hi: float) -> tuple:
    """CW spots of one RBN archive day (YYYYMMDD) between lo and hi kHz, as read_spots' dicts (+ the spotter's continent)."""
    import io
    import zipfile
    rows = []
    with zipfile.ZipFile(RBN_ZIP / f"{day}.zip") as z, z.open(z.namelist()[0]) as f:
        for line in io.TextIOWrapper(f, errors="ignore"):
            p = line.rstrip("\r\n").split(",")
            if len(p) < 13 or p[12] != "CW":                 # the header, other modes
                continue
            try:
                khz = float(p[3])
            except ValueError:
                continue
            if not lo <= khz <= hi:
                continue
            t = datetime.strptime(p[10], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            rows.append(dict(t=t, spotter=p[0], khz=khz, call=p[5], snr=int(p[9] or 0), wpm=int(p[11] or 0),
                             cq=p[8] == "CQ", cont=p[2]))
    return tuple(rows)


@functools.lru_cache(maxsize=4)
def _rbn_day_calls(day: str):
    """(times, calls) of every CW spot of one RBN archive day on any band, sorted by time."""
    import io
    import zipfile
    t, c = [], []
    with zipfile.ZipFile(RBN_ZIP / f"{day}.zip") as z, z.open(z.namelist()[0]) as f:
        for line in io.TextIOWrapper(f, errors="ignore"):
            p = line.rstrip("\r\n").split(",")
            if len(p) < 13 or p[12] != "CW":
                continue
            t.append(datetime.strptime(p[10], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
            c.append(p[5])
    o = np.argsort(t, kind="stable")
    return np.asarray(t)[o], np.asarray(c)[o]


def rbn_archive_calls(t0: float, t1: float) -> set:
    """Calls RBN spotted in CW on any band between t0 and t1."""
    out, d = set(), datetime.fromtimestamp(t0, timezone.utc).date()
    while datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() <= t1:
        tt, cc = _rbn_day_calls(d.strftime("%Y%m%d"))
        out.update(cc[np.searchsorted(tt, t0):np.searchsorted(tt, t1, side="right")].tolist())
        d = d.fromordinal(d.toordinal() + 1)
    return out


def rbn_archive(t0: float, t1: float, lo: float, hi: float) -> list:
    out, d = [], datetime.fromtimestamp(t0, timezone.utc).date()
    while datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() <= t1:
        out += [r for r in _rbn_day(d.strftime("%Y%m%d"), lo, hi) if t0 <= r["t"] <= t1]
        d = d.fromordinal(d.toordinal() + 1)
    return out


def slice_references(mt: dict, T0: float, T1: float, pad: float = 300.0) -> dict:
    """References for a replay slice [T0, T1] of a piece with meta mt, in the piece's band (centre +-0.45 rate):
    skim (the recall truth), rbn, iono (IonoSpotter's live spots), known (calls on RBN +-1 h), kind.
    Inside the telnet feeds' days: CW Skimmer on the same receiver (remote feed, OK1HRA spotters), the RBN feed and
    IonoSpotter's local feed; known = the RBN feed on any band. Outside them (e.g. the October recordings): the RBN
    archive, with European spotters' spots as the recall truth (no same-receiver reference), no IonoSpotter feed,
    known = the RBN archive on any band."""
    lo, hi = (mt["center"] - 0.45 * mt["rate"]) / 1e3, (mt["center"] + 0.45 * mt["rate"]) / 1e3
    inband = lambda lst: [s for s in lst if lo <= s["khz"] <= hi]                  # noqa: E731
    if FEEDS[0] <= T0 and T1 <= FEEDS[1]:
        rbn_log = sorted(LOGS.glob("rbn-*.log"))[0]
        return dict(kind="feeds",
                    skim=inband(read_spots(sorted(LOGS.glob("remote-*.log"))[0], T0 - pad, T1 + pad, "OK1HRA")),
                    rbn=inband(read_spots(rbn_log, T0 - pad, T1 + pad)),
                    iono=inband(read_spots(sorted(LOGS.glob("local-*.log"))[0], T0, T1)),
                    known={s["call"] for s in read_spots(rbn_log, T0 - 3600, T1 + 3600)})
    rbn = rbn_archive(T0 - pad, T1 + pad, lo, hi)
    return dict(kind="rbn-archive", skim=[r for r in rbn if r["cont"] == "EU"], rbn=rbn, iono=[],
                known=rbn_archive_calls(T0 - 3600, T1 + 3600))


def meta(path: Path) -> dict:
    d = {}
    for line in open(path):
        if ":" in line and not line.startswith("---"):
            k, v = line.split(":", 1)
            d[k.strip()] = v.strip()
    return dict(center=float(d["center_hz"]), rate=float(d["rate_hz"]), start=float(d["start_unix"]),
                frames=int(d["frames"]))


def render(iq: np.ndarray, rate: float, f_off: float, tone: float = 700.0, half_bw: float = 225.0) -> np.ndarray:
    """IQ [n] complex at `rate`, the line at f_off from the centre -> real 8 kHz audio, the line at `tone`."""
    x = iq.astype(np.complex128) * np.exp(-2j * np.pi * f_off * np.arange(len(iq)) / rate)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / rate)
    m = int(round(len(x) * FS_OUT / rate))
    Y = np.zeros(m, complex)
    keep = np.abs(f) < half_bw
    Y[np.round(f[keep] * m / FS_OUT).astype(int) % m] = X[keep]
    y = np.real(np.fft.ifft(Y) * np.exp(2j * np.pi * tone * np.arange(m) / FS_OUT))
    return (0.05 * y / (np.sqrt(np.mean(y ** 2)) + 1e-12)).astype(np.float32)


def lines(iq: np.ndarray, rate: float, f_off: float, span: float = 60.0, n: int = 2, sep: float = 25.0) -> list[float]:
    """The n strongest narrow lines within +-span Hz of f_off, at least sep Hz apart (Welch, 0.5 s segments)."""
    nn = int(rate // 2)
    segs = [iq[i:i + nn] for i in range(0, len(iq) - nn + 1, nn)]
    P = np.mean([np.abs(np.fft.fft(s * np.hanning(nn))) ** 2 for s in segs], axis=0)
    f = np.fft.fftfreq(nn, 1 / rate)
    m = np.flatnonzero(np.abs(f - f_off) <= span)
    out: list[float] = []
    for i in m[np.argsort(P[m])[::-1]]:
        if all(abs(f[i] - g) >= sep for g in out):
            out.append(float(f[i]))
        if len(out) == n:
            break
    return out


def refine(iq: np.ndarray, rate: float, f_off: float, span: float = 100.0) -> float:
    """The strongest narrow line within +-span Hz of f_off (Welch over 0.5 s segments). v1's choice."""
    n = int(rate // 2)
    segs = [iq[i:i + n] for i in range(0, len(iq) - n + 1, n)]
    P = np.mean([np.abs(np.fft.fft(s * np.hanning(n))) ** 2 for s in segs], axis=0)
    f = np.fft.fftfreq(n, 1 / rate)
    m = np.abs(f - f_off) <= span
    return float(f[m][np.argmax(P[m])])


def extract(a):
    os.makedirs(a.out, exist_ok=True)
    remote = sorted(LOGS.glob("remote-*.log"))[0]
    local = sorted(LOGS.glob("local-*.log"))[0]
    rbn = sorted(LOGS.glob("rbn-*.log"))[0]
    rng = np.random.default_rng(a.seed)
    rows = []
    pieces = sorted(IQ.glob("*.cf32"))
    mts = [meta(Path(str(cf) + ".meta")) for cf in pieces]
    T0 = min(m["start"] for m in mts) - 120
    T1 = max(m["start"] + m["frames"] / m["rate"] for m in mts) + 120
    all_remote = read_spots(remote, T0, T1, "OK1HRA")
    all_local = read_spots(local, T0, T1)
    all_rbn = read_spots(rbn, T0, T1)
    print(f"spots in the contest window: CW Skimmer {len(all_remote)}, IonoSpotter {len(all_local)}, RBN {len(all_rbn)}",
          flush=True)
    for cf in pieces:
        mt = meta(Path(str(cf) + ".meta"))
        band = cf.name.split("-")[1]
        t0, t1 = mt["start"], mt["start"] + mt["frames"] / mt["rate"]
        lo_khz, hi_khz = (mt["center"] - 0.45 * mt["rate"]) / 1e3, (mt["center"] + 0.45 * mt["rate"]) / 1e3
        sp = [s for s in all_remote if t0 + 25 <= s["t"] <= t1 - 3 and lo_khz <= s["khz"] <= hi_khz]
        if not sp:
            continue
        # stratified by SNR: equal numbers from the quartiles
        snr = np.array([s["snr"] for s in sp])
        qs = np.quantile(snr, [0, 0.25, 0.5, 0.75, 1.0])
        pick = []
        for i in range(4):
            idx = np.flatnonzero((snr >= qs[i]) & ((snr < qs[i + 1]) if i < 3 else (snr <= qs[i + 1])))
            pick += list(rng.choice(idx, size=min(len(idx), a.per_piece // 4), replace=False))
        loc = [x for x in all_local if t0 - 120 <= x["t"] <= t1 + 120]
        rb = [x for x in all_rbn if t0 - 120 <= x["t"] <= t1 + 120 and lo_khz <= x["khz"] <= hi_khz]
        mm = np.memmap(cf, np.complex64, "r")
        for k in sorted(pick):
            s = sp[k]
            f_off = s["khz"] * 1e3 - mt["center"]
            a0 = int((s["t"] - 22 - t0) * mt["rate"])
            a1 = int((s["t"] + 2 - t0) * mt["rate"])
            if a0 < 0 or a1 > len(mm):
                continue
            iq = np.asarray(mm[a0:a1])
            if a.lines:
                cands = lines(iq, mt["rate"], f_off, a.span, a.lines)
                f_ref = cands[0]
                audio = np.stack([render(iq, mt["rate"], g) for g in cands])
            else:
                f_ref = refine(iq, mt["rate"], f_off)
                audio = render(iq, mt["rate"], f_ref)
            near = lambda lst: any(x["call"] == s["call"] and abs(x["khz"] - s["khz"]) < 1.0 and abs(x["t"] - s["t"]) < 90
                                   for x in lst)                                       # noqa: E731
            r = dict(id=f"{band}-{int(s['t'])}-{s['call'].replace('/', '_')}", band=band, call=s["call"], snr=s["snr"],
                     wpm=s["wpm"], cq=s["cq"], khz=s["khz"], refined_hz=mt["center"] + f_ref, t=s["t"],
                     ionospotter=near(loc), rbn=near(rb), piece=cf.name)
            np.save(Path(a.out) / f"{r['id']}.npy", audio)
            rows.append(r)
        print(f"{cf.name}: {len(sp)} spots in range, {len(pick)} sampled", flush=True)
    with open(Path(a.out) / "index.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (Path(a.out) / "ABOUT.md").write_text(
        "# OK1HRA CQ WW 2026: CW Skimmer spots as 8 kHz snippets\n\nscripts/ok1hra_spots.py extract "
        f"--per-piece {a.per_piece} --seed {a.seed}; {len(rows)} snippets (22 s before + 2 s after each spot, the "
        "line refined within +-100 Hz, tone 700 Hz, |f| < 225 Hz). Labels: CW Skimmer's call only. OK1HRA's "
        "recordings: local evaluation only.\n")
    print(f"{len(rows)} snippets")


def lev1(a: str, b: str) -> bool:
    from subnoise.eval.score import lev
    return lev(a, b) == 1


def evaluate(a):
    import torch
    torch.set_num_threads(a.threads)
    import decode_wav as dw
    import eval_offair as eo
    from subnoise.eval.decoder import WIDE, Decoder
    from subnoise.features import stft_complex
    decs = eo.load_models(a.models)
    rows = [json.loads(l) for l in open(Path(a.data) / "index.jsonl")]
    os.makedirs(a.out, exist_ok=True)
    pred_path = Path(a.out) / "predictions.jsonl"
    done = {json.loads(l)["id"] for l in open(pred_path)} if pred_path.exists() else set()
    with open(pred_path, "a") as fo:
        for i, r in enumerate(rows):
            if r["id"] in done:
                continue
            xs = np.load(Path(a.data) / f"{r['id']}.npy")
            hyp = {}
            for x in (xs if xs.ndim == 2 else xs[None]):
                z = stft_complex(dw.to_tile_rate(x, FS_OUT, 700.0), WIDE)
                mag = np.abs(z).astype(np.float32)
                for m, d in decs.items():
                    h = ("".join(t for _, t in d.decode_timed(z if d.wants_complex else mag))
                         if isinstance(d, Decoder) else d.decode(x, FS_OUT, 700.0))
                    hyp[m] = (hyp[m] + " | " + h) if m in hyp else h
            fo.write(json.dumps({**r, "hyp": hyp}) + "\n")
            if (i + 1) % 50 == 0:
                fo.flush()
                print(f"{i + 1} snippets", flush=True)
    summary(pred_path, Path(a.out) / "summary.md")


def summary(pred_path, out_md=None):
    import eval_offair as eo
    rows = [json.loads(l) for l in open(pred_path)]
    models = list(rows[0]["hyp"]) if rows else []
    groups = collections.defaultdict(lambda: collections.Counter())

    def bins(r):
        s = r["snr"]
        return ["all", "SNR < 10" if s < 10 else "SNR 10-19" if s < 20 else "SNR >= 20",
                f"IonoSpotter {'spotted' if r['ionospotter'] else 'missed'}"]
    for r in rows:
        for b in bins(r):
            groups[b]["n"] += 1
            groups[b]["iono"] += r["ionospotter"]
            groups[b]["rbn"] += r["rbn"]
            for m in models:
                toks = [t for part in r["hyp"][m].split("|") for t in eo.norm(part).split()]
                groups[b][m] += r["call"] in toks
                groups[b][m + "_bust"] += any(lev1(r["call"], t) for t in toks if t != r["call"])
    keys = ["all", "SNR < 10", "SNR 10-19", "SNR >= 20", "IonoSpotter spotted", "IonoSpotter missed"]
    lines = [f"# OK1HRA CQ WW spotted-call recall ({pred_path})\n",
             "Whether a call CW Skimmer already spotted appears in the decode of the 22 s before the spot, on the "
             "spot's line(s): an annotation-recall measure, not a blind skimmer score (no channelizer, tracking or "
             "false-spot adjudication).\n",
             "Recall % (busts %: a token one edit from the call); IonoSpotter / RBN: spotted the same call within 90 s. "
             "SNR is CW Skimmer's own scale.\n",
             "| group | n | IonoSpotter | RBN | " + " | ".join(models) + " |", "|---|---|---|---|" + "---|" * len(models)]
    for k in keys:
        g = groups[k]
        if not g["n"]:
            continue
        lines.append(f"| {k} | {g['n']} | {100 * g['iono'] / g['n']:.0f} % | {100 * g['rbn'] / g['n']:.0f} % | " +
                     " | ".join(f"{100 * g[m] / g['n']:.0f} % ({100 * g[m + '_bust'] / g['n']:.0f})" for m in models) + " |")
    text = "\n".join(lines)
    print(text)
    if out_md:
        Path(out_md).write_text(text + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--per-piece", type=int, default=60)
    e.add_argument("--seed", type=int, default=1)
    e.add_argument("--lines", type=int, default=0,
                   help="v2: keep the N strongest lines within +-span Hz (each a row of the .npy); a call counts as "
                        "copied if any line's decode contains it, as a skimmer decodes every line (0 = v1: one line "
                        "within +-100 Hz)")
    e.add_argument("--span", type=float, default=60.0)
    e.add_argument("--out", required=True)
    v = sub.add_parser("eval")
    v.add_argument("--data", required=True)
    v.add_argument("--models", nargs="+", required=True)
    v.add_argument("--threads", type=int, default=2)
    v.add_argument("--out", required=True)
    s = sub.add_parser("summary")
    s.add_argument("path")
    a = ap.parse_args()
    {"extract": extract, "eval": evaluate, "summary": lambda a: summary(a.path)}[a.cmd](a)


if __name__ == "__main__":
    main()
