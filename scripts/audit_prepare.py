"""Blind listening audit of unconfirmed replay spots (runs/skimmer/oct17_preregistered.txt: a random sample of 50
unconfirmed call spots per model pair is checked by ear before any verdict that rests on false spots).

    python -I scripts/audit_prepare.py --dirs runs/skimmer/o1_20m_* --models rc1 m1b_1p --n 50 \
        --out /mnt/data/subnoise/derived/audit_o1

Pool: the union of both models' spots at the current policy (2 transmissions, rivals) that the referee does not
confirm (spot_policy status "false" or "bust"), one item per (slice, call, kHz). Random sample (--seed). Per item up
to two transmissions in which a model read the call, cut from the OK1HRA IQ (+-1 s) and rendered at 700 Hz as 8 kHz
WAV. The page shows only the call and the audio (no model names, no decodes); the key (which model spotted it,
status, readings) goes to key.json; per item the listener answers whether the call is sent and who sends it (runner / caller / QSO), which the page does not load. Answers autosave in the browser and are exported
as audit_labels.json. Everything stays local (OK1HRA's recordings are never uploaded or committed).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import random
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
FS = 8000

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Spot audit</title><style>
:root{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#deded8;--acc:#2a6fdb;--sel:#e3edfc}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ececea;--mut:#9a9a94;--card:#1f1f1d;--line:#34342f;--acc:#7aa7f0;--sel:#24324a}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0;padding:16px;max-width:760px;margin-inline:auto}
h1{font-size:20px;margin:0 0 4px}p.m{color:var(--mut);margin:0 0 16px}
.it{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:0 0 10px}
.call{font:600 20px ui-monospace,monospace}.hd{display:flex;justify-content:space-between;align-items:baseline}
audio{width:100%;margin:6px 0}.b{display:flex;flex-wrap:wrap;gap:6px}
button{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg);cursor:pointer}
button.on{background:var(--sel);border-color:var(--acc)}input{font:inherit;width:100%;box-sizing:border-box;margin-top:6px;padding:5px;
border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}
#bar{position:sticky;top:0;background:var(--bg);padding:8px 0;display:flex;gap:10px;align-items:center;z-index:1}
</style></head><body>
<h1>Unconfirmed spot audit</h1>
<p class="m">For each item: is the shown call actually sent in the audio, and who sends it? Model names are hidden. Answers save in this browser; export when done.</p>
<div id="bar"><span id="pr"></span><button id="ex">Export audit_labels.json</button></div>
<div id="list"></div>
<script>
const ITEMS = __ITEMS__;
const KEY = "subnoise_audit___TAG__";
const OPTS = [["yes","Call is sent (real)"],["bust","Similar call sent (bust)"],["no","Not there (invented)"],["unsure","Can't tell"]];
const ROLES = [["runner","Runner (CQ / TEST, holds the frequency)"],["caller","Caller (answers someone)"],["qso","In a QSO (DE / ragchew)"],["unsure","Can't tell"]];
let lab = {}; try { lab = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { lab = {}; }
function save(){ try { localStorage.setItem(KEY, JSON.stringify(lab)); } catch (e) {} pr(); }
function pr(){ document.getElementById("pr").textContent = Object.values(lab).filter(v=>v.a).length + " / " + ITEMS.length + " answered"; }
const L = document.getElementById("list");
ITEMS.forEach((it, i) => {
  const d = document.createElement("div"); d.className = "it";
  d.innerHTML = `<div class="hd"><span class="call">${it.call}</span><span class="m">#${i+1} · ${it.khz} kHz</span></div>` +
    it.wav.map(w => `<audio controls preload="none" src="${w}"></audio>`).join("") + `<div class="b"></div>` +
    `<div class="m" style="margin:8px 0 4px">Who sends it?</div><div class="b r"></div>` +
    `<input placeholder="note (what you hear, optional)">`;
  const b = d.querySelector(".b"), br = d.querySelector(".b.r"), inp = d.querySelector("input"), cur = lab[it.id] || {};
  inp.value = cur.note || "";
  OPTS.forEach(([v, t]) => { const x = document.createElement("button"); x.textContent = t; if (cur.a === v) x.className = "on";
    x.onclick = () => { lab[it.id] = Object.assign(lab[it.id] || {}, {a: v}); b.querySelectorAll("button").forEach(y => y.className = "");
      x.className = "on"; save(); }; b.appendChild(x); });
  ROLES.forEach(([v, t]) => { const x = document.createElement("button"); x.textContent = t; if (cur.role === v) x.className = "on";
    x.onclick = () => { lab[it.id] = Object.assign(lab[it.id] || {}, {role: v}); br.querySelectorAll("button").forEach(y => y.className = "");
      x.className = "on"; save(); }; br.appendChild(x); });
  inp.oninput = () => { lab[it.id] = Object.assign(lab[it.id] || {}, {note: inp.value}); save(); };
  L.appendChild(d);
});
document.getElementById("ex").onclick = () => { const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify({tag: "__TAG__", exported: new Date().toISOString(), labels: lab}, null, 1)], {type: "application/json"}));
  a.download = "audit_labels.json"; a.click(); };
pr();
</script></body></html>
"""


def write_wav(path: Path, x: np.ndarray):
    x = x / (np.max(np.abs(x)) + 1e-9) * 0.7
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(FS)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def unconfirmed(prep):
    """Unique keys a model spots at the current policy (2 tx, rivals) that the referee does not confirm."""
    keys = {key for c, k, rw, key in prep.rows if k >= 2 and not rw}
    return {k: prep.status[k] for k in keys if prep.status[k] != "good"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--models", nargs=2, required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import spot_policy as sp
    from ok1hra_spots import find_piece, meta, refine, render
    from skimmer_replay import spots_of
    onair = sp.OnAir()
    pool = []
    slices = {}
    for d in sorted(a.dirs):
        sl = sp.load_slice(Path(d))
        slices[sl["name"]] = sl
        un = {m: unconfirmed(sp.Prepared(sl, sp.raw_spots(sl, m), onair)) for m in a.models}
        for key in sorted(set(un[a.models[0]]) | set(un[a.models[1]])):
            st = un[a.models[0]].get(key) or un[a.models[1]].get(key)
            pool.append(dict(slice=sl["name"], call=key[0], kb=key[1], status=st,
                             by=[m for m in a.models if key in un[m]]))
    rng = random.Random(a.seed)
    items = rng.sample(pool, min(a.n, len(pool)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    page, key = [], []
    for i, it in enumerate(items):
        sl = slices[it["slice"]]
        recs = []
        for r in sl["recs"]:
            for m in a.models:
                h = r["hyp"].get(m)
                if h and any(c == it["call"] and abs(f / 1e3 - it["kb"]) <= 1.0 for c, f, _ in spots_of(h, r["khz"] * 1e3, r["t0"])):
                    recs.append(r)
                    break
        recs.sort(key=lambda r: r["t0"])
        pick = [recs[0]] + ([recs[-1]] if len(recs) > 1 else [])
        mt = meta(Path(str(find_piece(sl["piece"])) + ".meta"))
        rate = mt["rate"]
        mm = np.memmap(find_piece(sl["piece"]), np.complex64, "r")
        wavs = []
        for j, r in enumerate(pick):
            t0, t1 = r["t0"], r["t1"]
            if t1 - t0 > 25.0:      # long run (e.g. a contest station): +-12 s around the call's place in the text
                h = next(r["hyp"][m] for m in a.models if r["hyp"].get(m) and it["call"] in r["hyp"][m].replace(" ", ""))
                frac = max(0, h.replace(" ", "").find(it["call"])) / max(1, len(h.replace(" ", "")))
                tc = t0 + frac * (t1 - t0)
                t0, t1 = max(t0, tc - 12.0), min(t1, tc + 12.0)
            a0, a1 = int((t0 - mt["start"]) * rate), int((t1 - mt["start"]) * rate)
            seg = np.asarray(mm[max(0, a0):a1])
            f_off = r["khz"] * 1e3 - mt["center"]
            x = render(seg, rate, refine(seg, rate, f_off, span=25.0))
            name = f"a{i:03d}_{j}.wav"
            write_wav(out / name, x)
            wavs.append(name)
        iid = f"{it['slice']}|{it['call']}|{it['kb']}"
        page.append(dict(id=iid, call=it["call"], khz=it["kb"], wav=wavs))
        key.append(dict(it, id=iid, readings=[{m: r["hyp"].get(m) for m in a.models} | {"t0": r["t0"], "khz": r["khz"]}
                                               for r in recs]))
    tag = out.name
    (out / "index.html").write_text(PAGE.replace("__ITEMS__", json.dumps(page)).replace("__TAG__", tag))
    (out / "key.json").write_text(json.dumps(dict(models=a.models, pool=len(pool), seed=a.seed, items=key), indent=1))
    by = {m: sum(m in it["by"] for it in pool) for m in a.models}
    print(f"pool {len(pool)} unconfirmed (by model {by}), sampled {len(items)} -> {out}/index.html")


if __name__ == "__main__":
    main()
