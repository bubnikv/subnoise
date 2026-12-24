"""scripts/night_report.py on synthetic eval CSVs with known shifts."""
import csv
import importlib.util
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("night_report", ROOT / "scripts/night_report.py")
nr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nr)


def write(d, name, shift, floor=0.0, groups=("speed", "pauses")):
    with open(d / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "condition", "decoder", "snr500_db", "payload_chars", "payload_errors"])
        for g in groups:
            for c in range(3):
                for s in range(-10, 21):
                    cer = 1 / (1 + math.exp((s - shift - c) / 1.5)) + floor
                    w.writerow([g, f"c{c}", name, s, 1000, round(1000 * min(cer, 1.0))])


def test_report(tmp_path):
    write(tmp_path, "run5a", 0.0)
    write(tmp_path, "run5a_s1000", 0.05)
    write(tmp_path, "run6a", -0.6)
    write(tmp_path, "run6b", -0.5)
    write(tmp_path, "run7", 0.1)
    write(tmp_path, "run5a_blk20", 0.0, floor=0.02)
    write(tmp_path, "run5a_sil1.2", 0.0, floor=0.001)
    write(tmp_path, "run5a_sil2.0", 0.0, floor=0.01)
    t = nr.report(tmp_path)
    line = {ln.split(":")[0]: ln for ln in t.splitlines() if ln.startswith("- ")}
    assert line["- long pauses (A)"].endswith("**better**")
    assert "within noise" in line["- dropout off (A)"]
    assert "B1 running norm (B): not run" in t
    assert "lowest mean high-SNR CER: silence 1.2 s" in t


def test_short_section(tmp_path):
    write(tmp_path, "run5a", 0.0)
    for name, false_chars in (("e04_sh", 0), ("run8_sh", 50)):   # run8: false text in the noise
        with open(tmp_path / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["group", "condition", "decoder", "snr500_db", "payload_chars", "payload_errors",
                        "full_errors"])
            for s in range(-10, 21):
                e = round(1000 / (1 + math.exp(s / 1.5))) if s < 10 else 0
                w.writerow(["short", "callsign, 25 WPM", name, s, 1000, e, e + false_chars])
    t = nr.report(tmp_path)
    row = next(ln for ln in t.splitlines() if ln.startswith("| callsign, 25 WPM"))
    e04, run8 = [c.strip() for c in row.split("|")[2:4]]
    assert e04.endswith("/ 0.00") and run8.endswith("/ 5.00")     # strict CER at >= +10 dB
    assert e04.split(" / ")[0] == run8.split(" / ")[0]             # same payload crossing
