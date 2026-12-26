"""Indexes of the CQ WW CW public logs for the contest replay (local data: research only, never republished).

    python -I scripts/cqww_index.py --logs /mnt/data/subnoise/contest-logs/cqww-cw --out /mnt/data/subnoise/derived/cqww

Writes
- scp_2005_2025.tsv: a known-call list as MASTER.SCP is made (calls from earlier years' logs only, so nothing of the
  2026 contest leaks into a spot policy): call, years it submitted a log, logs it appears in as worked;
- qso_2026.npz: every QSO line of 2026 (unix minute, kHz, own call, worked call): who was on the air where and when
  during OK1HRA's recording, both sides of each contact (a station answering a CQ included), the replay's referee
  for spots nobody else reported.
"""
from __future__ import annotations

import argparse
import calendar
import collections
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np


def parse(path: Path):
    """-> (own call of the log, [(unix_minute, khz, own, worked)])."""
    own, qsos = None, []
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return None, []
    for ln in lines:
        if ln.startswith("CALLSIGN:"):
            own = ln.split(":", 1)[1].strip().upper() or None
        elif ln.startswith("QSO:"):
            f = ln.split()
            if len(f) < 10:
                continue
            try:
                khz = float(f[1])
                y, mo, d = (int(v) for v in f[3].split("-"))
                hh, mm = int(f[4][:2]), int(f[4][2:4])
            except (ValueError, IndexError):
                continue
            t = calendar.timegm((y, mo, d, hh, mm, 0))
            qsos.append((t, khz, f[5].upper(), f[8].upper()))
    return own, qsos


def _year(job):
    path, = job
    own, q = parse(path)
    return own, sorted({w for _, _, _, w in q})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    years = sorted(int(p.name) for p in Path(a.logs).iterdir() if p.is_dir() and p.name.isdigit())
    own_years, worked = collections.Counter(), collections.Counter()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for y in years:
            if y >= 2026:
                continue
            files = sorted((Path(a.logs) / str(y)).glob("*.log"))
            for own, w in pool.imap_unordered(_year, [(f,) for f in files], chunksize=32):
                if own:
                    own_years[own] += 1
                worked.update(w)
            print(f"{y}: {len(files)} logs, {len(worked)} calls so far", file=sys.stderr, flush=True)
        calls = sorted(set(own_years) | set(worked))
        with open(out / "scp_2005_2025.tsv", "w") as f:
            f.write("# call\tyears_logged\tlogs_worked_in (CQ WW CW public logs 2005-2025; local research only)\n")
            for c in calls:
                f.write(f"{c}\t{own_years[c]}\t{worked[c]}\n")
        files = sorted((Path(a.logs) / "2026").glob("*.log"))
        rows = []
        for own, q in pool.imap_unordered(parse, files, chunksize=32):
            rows += q
    rows.sort()
    np.savez(out / "qso_2026.npz", t=np.array([r[0] for r in rows], np.int64),
             khz=np.array([r[1] for r in rows], np.float64),
             own=np.array([r[2] for r in rows]), worked=np.array([r[3] for r in rows]))
    (out / "ABOUT.md").write_text(
        "# CQ WW CW log indexes\n\nscripts/cqww_index.py from contest-logs/cqww-cw (see its ABOUT.md): "
        f"scp_2005_2025.tsv ({len(calls)} calls seen in 2005-2025 logs: a MASTER.SCP stand-in without 2026), "
        f"qso_2026.npz ({len(rows)} QSO lines of 2026: unix minute, kHz, own, worked). Research only; the logs "
        "carry station identities, do not republish derived per-station data.\n")
    print(f"{len(calls)} known calls, {len(rows)} QSO lines in 2026")


if __name__ == "__main__":
    main()
