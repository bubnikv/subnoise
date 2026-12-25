"""Gates of the gocw and Takahashi adapters against their upstreams' golden vectors (skipped without the downloads)."""
import json
import struct
from pathlib import Path

import numpy as np
import pytest

GOCW = Path("/mnt/data/subnoise/models/repos/bigsk05-cw-train/artifacts")
TAKA = Path("/mnt/data/subnoise/models/repos/takahashi-cw-decoder")


@pytest.mark.skipif(not (GOCW / "golden.bin").exists(), reason="cw-train not downloaded")
def test_gocw_matches_golden():
    from subnoise.eval.external import GoCW, gocw_decode_runs
    g = GoCW(GOCW / "model.bin")
    raw = (GOCW / "golden.bin").read_bytes()
    pos, n = 12, struct.unpack("<q", raw[4:12])[0]
    for _ in range(n):
        ln = struct.unpack("<i", raw[pos:pos + 4])[0]; pos += 4 + ln
        sr, _tone = struct.unpack("<dd", raw[pos:pos + 16]); pos += 16
        nw = struct.unpack("<q", raw[pos:pos + 8])[0]; pos += 8
        wav = np.frombuffer(raw[pos:pos + 4 * nw], np.float32); pos += 4 * nw
        f0 = struct.unpack("<d", raw[pos:pos + 8])[0]; pos += 8
        nf = struct.unpack("<q", raw[pos:pos + 8])[0]; pos += 8 + 4 * nf
        npp = struct.unpack("<q", raw[pos:pos + 8])[0]; pos += 8
        p = np.frombuffer(raw[pos:pos + 4 * npp], np.float32); pos += 4 * npp
        ol = struct.unpack("<i", raw[pos:pos + 4])[0]; pos += 4
        out = raw[pos:pos + ol].decode(); pos += ol
        pm, _, _ = g.probs(wav, int(sr), f0)
        assert np.abs(pm - p).max() < 1e-5
        assert gocw_decode_runs(pm) == out


@pytest.mark.skipif(not (TAKA / "web/tests/fixtures/golden.json").exists(), reason="cw-decoder not downloaded")
def test_takahashi_matches_golden_tokens():
    import torch
    from subnoise.eval.external import TakahashiCW
    m = TakahashiCW(TAKA)
    fx = TAKA / "web/tests/fixtures"
    for c in json.loads((fx / "golden.json").read_text()):
        x = np.fromfile(fx / c["waveFile"], "<f4")
        with torch.no_grad():
            lp = torch.log_softmax(m.net(torch.from_numpy(m._mel(x))[None]).float(), -1)[0].numpy()
        am, toks, prev = lp.argmax(-1), [], -1
        for t in am:
            if t != prev and t != 0:
                toks.append(int(t))
            prev = t
        assert toks == c["tokenIds"]
        if c["name"] == "oubun":
            assert m.decode(x, 8000) == c["textEuropean"]
