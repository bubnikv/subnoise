"""Benchmark the simulator and dump a few example WAVs for listening."""
import sys, time, wave
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from subnoise.data import SyntheticCW

out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
ds = SyntheticCW(seed=0, n_ant=int(sys.argv[2]) if len(sys.argv) > 2 else 1)
rng = np.random.default_rng(0)
t = time.time(); n = 40
for i in range(n):
    f, tgt, snr = ds.sample(rng)
dt = (time.time() - t) / n
print(f"{dt*1000:.1f} ms per 12 s scene (single core) -> ~{1/dt:.1f} scenes/s/core; feats {f.shape}")
if out:
    from subnoise.sim.scene import random_scene_config, render_scene
    out.mkdir(parents=True, exist_ok=True)
    for i in range(8):
        cfg = random_scene_config(rng, 1.0, n_ant=ds.n_ant)
        sc = render_scene(cfg, rng)
        p = out / f"scene{i}.wav"
        with wave.open(str(p), "wb") as w:
            w.setnchannels(sc.audio.shape[0]); w.setsampwidth(2); w.setframerate(cfg.fs)
            w.writeframes((np.clip(sc.audio.T, -1, 1) * 32767).astype("<i2").tobytes())
        snr = cfg.target.snr_db if cfg.target else None
        ch = cfg.target.channel.name if cfg.target else "-"
        print(p.name, f"snr={snr and round(snr,1)} ch={ch} qrm={len(cfg.qrm)} wpm={cfg.target and round(cfg.target.style.wpm)} {cfg.target and cfg.target.style.keyer} text={sc.target_text!r}")
