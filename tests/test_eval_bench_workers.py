"""eval_bench --decode-workers: decoding in forked workers gives the main process's text, in order."""
import importlib.util
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def build():
    subprocess.run([str(ROOT / "engine/kernel/stream/build.sh")], check=True, capture_output=True)


def test_decode_workers_same_text():
    from test_kernel_stream import _model
    from subnoise.eval.kernel_decoder import KernelDecoder
    spec = importlib.util.spec_from_file_location("eval_bench", ROOT / "scripts/eval_bench.py")
    eb = importlib.util.module_from_spec(spec)
    sys.modules["eval_bench"] = eb          # the pool pickles _decode_chunk by module name
    spec.loader.exec_module(eb)
    dec = KernelDecoder(_model())
    rng = np.random.default_rng(3)
    mags = [np.abs(rng.normal(size=(int(n), 11)) + 1j * rng.normal(size=(int(n), 11))).astype(np.float32)
            for n in rng.integers(300, 1500, 11)]
    fixed = [None] * len(mags)
    ref = eb.decode_split(dec, None, 0, mags, fixed)
    eb._DEC = dec
    with mp.get_context("fork").Pool(3) as pool:
        par = eb.decode_split(dec, pool, 3, mags, fixed)
    assert par == ref and len(ref) == len(mags) and sum(map(len, ref)) > 0
