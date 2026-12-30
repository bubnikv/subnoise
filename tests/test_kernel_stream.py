"""The streaming kernel (libdcws.so) equals one PyTorch forward pass over the whole stream."""
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from subnoise.config import ModelConfig
from subnoise.model import NarrowConformer

ROOT = Path(__file__).resolve().parents[1]
SSE = ["sse"] if (ROOT / "engine/kernel/build/libdcws_sse.so").exists() else []   # x86-64 builds
ST = dict(in_channels=2, input_norm="running", frontend_norm="batch", pos_enc="rel", attn_left=20, attn_right=5,
          aux_heads=True)


@pytest.fixture(scope="module", autouse=True)
def build():
    subprocess.run([str(ROOT / "engine/kernel/stream/build.sh")], check=True, capture_output=True)


def _model(**kw):
    torch.manual_seed(0)
    m = NarrowConformer(ModelConfig(**{**ST, **kw}))
    with torch.no_grad():                 # non-trivial BatchNorm statistics and relative bias
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.uniform_(-0.5, 0.5)
                mod.running_var.uniform_(0.5, 2.0)
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.uniform_(-0.2, 0.2)
        for b in m.modules():
            if hasattr(b, "rel_bias"):
                b.rel_bias.normal_(0, 0.5)
            if hasattr(b, "down"):        # multirate: a pair projection away from the plain average
                b.down.weight.add_(torch.randn_like(b.down.weight) * 0.1)
                b.down.bias.uniform_(-0.2, 0.2)
    return m.eval()


def _check(m, tmp_path, T=333, blocks=(1, 7, 16, 64), lib="opt"):
    from subnoise.export_stream import export
    from subnoise.kernel_stream import StreamKernel
    blob = tmp_path / "m.dcws"
    export(m, str(blob))
    k = StreamKernel(str(blob), lib)
    x = np.abs(np.random.default_rng(1).normal(size=(2, T, 3))).astype(np.float32)
    with torch.no_grad():
        lp_ref, key_ref, _ = m(torch.from_numpy(x)[None], return_aux=True)
    lp_ref, key_ref = lp_ref[0].numpy(), key_ref[0].numpy()
    for blk in blocks:
        lp, key = k.run(x.transpose(1, 0, 2), block=blk)
        assert lp.shape == lp_ref.shape
        assert np.abs(lp - lp_ref).max() < 1e-3, blk
        assert np.abs(key - key_ref).max() < 1e-3, blk


@pytest.mark.parametrize("lib", ["opt", "generic", "ref"] + SSE)
def test_matches_pytorch_d64(tmp_path, lib):
    _check(_model(), tmp_path, lib=lib)


@pytest.mark.parametrize("lib", ["opt"] + SSE)
def test_matches_pytorch_d96(tmp_path, lib):
    _check(_model(d_model=96, ff_dim=192), tmp_path, blocks=(16,), lib=lib)


@pytest.mark.skipif(not SSE, reason="x86-64 runtime dispatch only")
def test_x86_dispatch_picks_and_can_be_forced():
    """libdcws.so on x86-64 picks AVX2+FMA (+ AVX-VNNI where present) where the CPU has it, else SSE2; DCWS_ISA=sse
    / avx2 forces that variant."""
    import os
    import sys
    code = ("import ctypes, sys; L = ctypes.CDLL(sys.argv[1]); L.dcws_isa.restype = ctypes.c_char_p; "
            "print(L.dcws_isa().decode())")
    lib = str(ROOT / "engine/kernel/build/libdcws.so")
    run = lambda env: subprocess.run([sys.executable, "-c", code, lib], env=env, capture_output=True,
                                     text=True, check=True).stdout.strip()
    has_avx2 = "avx2" in open("/proc/cpuinfo").read() and " fma" in open("/proc/cpuinfo").read()
    has_vnni = "avx_vnni" in open("/proc/cpuinfo").read()
    assert run(dict(os.environ)) == ("avx2+vnni" if has_avx2 and has_vnni else "avx2" if has_avx2 else "sse")
    assert run(dict(os.environ, DCWS_ISA="sse")) == "sse"
    if has_avx2:
        assert run(dict(os.environ, DCWS_ISA="avx2")) == "avx2"


def test_short_and_odd_streams(tmp_path):
    m = _model()
    for T in (1, 2, 3, 30, 51):
        _check(m, tmp_path, T=T, blocks=(16,))


def test_run13_s4(tmp_path):
    ck = ROOT / "checkpoints/run13_s4/best.pt"
    if not ck.exists():
        pytest.skip("no run13_s4")
    from subnoise.export_stream import load_ckpt
    _check(load_ckpt(str(ck)), tmp_path, T=1200, blocks=(16,))


def test_magnitude_input_matches_running_normalize(tmp_path):
    """The kernel's own running normalisation (q90 / q20 by selection, every 8 frames, warm-up) = features'."""
    from subnoise.config import FeatureConfig
    from subnoise.export_stream import export
    from subnoise.features import running_normalize
    from subnoise.kernel_stream import StreamKernel
    m = _model()
    export(m, str(tmp_path / "m.dcws"))
    k = StreamKernel(str(tmp_path / "m.dcws"))
    rng = np.random.default_rng(3)
    for T in (40, 67, 500, 1501):
        mag = np.abs(rng.normal(size=(T, 3)) + 1j * rng.normal(size=(T, 3))).astype(np.float32)
        mag[T // 3:T // 2, 1] *= 30.0                       # a keyed stretch: the level must follow
        feats = running_normalize(mag, FeatureConfig(normalization="running"))
        with torch.no_grad():
            lp_ref, key_ref, _ = m(torch.from_numpy(feats)[None], return_aux=True)
        lp, key = k.run(mag, block=13, mag=True)
        assert np.abs(lp - lp_ref[0].numpy()).max() < 2e-3, T
        assert np.abs(key - key_ref[0].numpy()).max() < 2e-3, T


@pytest.mark.parametrize("kw", [{}, dict(n_layers=4, layer_rates="1,2,2,1")])
def test_many_channels_equal_one_at_a_time(tmp_path, kw):
    from subnoise.export_stream import export
    from subnoise.kernel_stream import StreamKernel
    m = _model(**kw)
    export(m, str(tmp_path / "m.dcws"))
    k = StreamKernel(str(tmp_path / "m.dcws"))
    rng = np.random.default_rng(4)
    xs = [np.abs(rng.normal(size=(T, 2, 3))).astype(np.float32) for T in (5, 100, 333, 640, 1, 77, 400)]
    multi = k.run_multi(xs, block=16)
    for x, (lp, key) in zip(xs, multi):
        lp1, key1 = k.run(x, block=16)
        assert lp.shape == lp1.shape and np.abs(lp - lp1).max() < 1e-5 and np.abs(key - key1).max() < 1e-5


def test_short_output_buffer_refused_without_loss(tmp_path):
    """CODEX follow-up P1: a call that could not store all its output returns -2 and consumes nothing."""
    import ctypes
    from subnoise.export_stream import export
    from subnoise.kernel_stream import StreamKernel, _f
    m = _model()
    export(m, str(tmp_path / "m.dcws"))
    k = StreamKernel(str(tmp_path / "m.dcws"))
    x = np.ascontiguousarray(np.abs(np.random.default_rng(5).normal(size=(1200, 2, 3))), np.float32)
    ref_lp, ref_key = k.run(x, block=1200)
    assert ref_lp.shape[0] == 600
    L = k.lib
    ch = k._open(False)
    lp = np.zeros((700, 42), np.float32)
    key = np.zeros(700, np.float32)
    assert L.dcws_push(ch, x.ctypes.data_as(_f), 1200, lp.ctypes.data_as(_f), key.ctypes.data_as(_f), 1) == -2
    assert L.dcws_out_capacity(ch, 1200) == 600
    n = L.dcws_push(ch, x.ctypes.data_as(_f), 1200, lp.ctypes.data_as(_f), key.ctypes.data_as(_f), 600)
    assert 0 < n < 600
    assert L.dcws_flush(ch, lp[n:].ctypes.data_as(_f), key[n:].ctypes.data_as(_f), 1) == -2
    n += L.dcws_flush(ch, lp[n:].ctypes.data_as(_f), key[n:].ctypes.data_as(_f), 700 - n)
    L.dcws_close(ch)
    assert n == 600 and np.abs(lp[:n] - ref_lp).max() == 0 and np.abs(key[:n] - ref_key).max() == 0


def test_binding_runs_under_python_O(tmp_path):
    """The native calls must not sit inside assert statements (python -O strips them)."""
    import subprocess
    import sys
    from subnoise.export_stream import export
    m = _model()
    export(m, str(tmp_path / "m.dcws"))
    code = ("import sys, numpy as np; sys.path.insert(0, %r); from subnoise.kernel_stream import StreamKernel; "
            "k = StreamKernel(%r); x = np.ones((1200, 2, 3), np.float32); "
            "print(k.run_multi([x], block=32)[0][0].shape[0], k.run(x)[0].shape[0])") % (str(ROOT), str(tmp_path / "m.dcws"))
    out = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["600", "600"]


@pytest.mark.parametrize("lib", ["ref", "opt", "generic"] + SSE)
@pytest.mark.parametrize("T", [333, 334, 401, 1203])
def test_matches_pytorch_multirate(tmp_path, lib, T):
    m = _model(n_layers=4, layer_rates="1,2,2,1")
    _check(m, tmp_path, T=T, lib=lib)


def test_multirate_d96_rate2_first_and_last(tmp_path):
    m = _model(n_layers=3, layer_rates="2,1,2", d_model=96, ff_dim=192, n_heads=4)
    _check(m, tmp_path, T=777)


@pytest.mark.parametrize("heads", [dict(trunc_head=True, join_head=True), dict(trunc_head=True), dict(join_head=True)])
@pytest.mark.parametrize("lib", ["opt", "generic"] + SSE)
def test_auxiliary_logits_match_pytorch(tmp_path, lib, heads):
    """The word-completeness and run-together heads through the kernel (blob n_aux 4, dcws_push_multi_aux): the
    same logits as PyTorch; a missing head reads -30 (never). The key-down logit and the classes as before, also
    through the plain dcws_push (and the reference kernel loads the blob)."""
    from subnoise.export_stream import export
    from subnoise.kernel_stream import StreamKernel
    m = _model(**heads)
    with torch.no_grad():
        for name in ("aux_trunc", "aux_join"):
            if hasattr(m, name):
                getattr(m, name).bias.uniform_(-1, 1)
    blob = tmp_path / "m.dcws"
    export(m, str(blob))
    k = StreamKernel(str(blob), lib)
    assert k.has_key == 4
    x = np.abs(np.random.default_rng(2).normal(size=(2, 333, 3))).astype(np.float32)
    with torch.no_grad():
        out = m(torch.from_numpy(x)[None], return_aux=True, return_trunc=bool(heads.get("trunc_head")),
                return_join=bool(heads.get("join_head")))
    lp_ref, key_ref = out[0][0].numpy(), out[1][0].numpy()
    rest = list(out[3:])
    tr = rest.pop(0)[0].numpy() if heads.get("trunc_head") else np.full((lp_ref.shape[0], 2), -30.0)
    jn = rest.pop(0)[0].numpy() if heads.get("join_head") else np.full(lp_ref.shape[0], -30.0)
    for blk in (1, 16, 64):
        lp, key, aux = k.run_aux(x.transpose(1, 0, 2), block=blk)
        assert lp.shape == lp_ref.shape and aux.shape == (lp_ref.shape[0], 3)
        assert np.abs(lp - lp_ref).max() < 1e-3 and np.abs(key - key_ref).max() < 1e-3
        assert np.abs(aux[:, :2] - tr).max() < 1e-3 and np.abs(aux[:, 2] - jn).max() < 1e-3
    lp2, key2 = k.run(x.transpose(1, 0, 2), block=16)            # the plain API: classes and key-down as before
    assert np.abs(lp2 - lp_ref).max() < 1e-3 and np.abs(key2 - key_ref).max() < 1e-3
    if lib == "opt":
        lpr, keyr = StreamKernel(str(blob), "ref").run(x.transpose(1, 0, 2), block=16)
        assert np.abs(lpr - lp_ref).max() < 1e-3 and np.abs(keyr - key_ref).max() < 1e-3


@pytest.mark.parametrize("lib", ["opt", "generic"] + SSE)
def test_int8_matches_emulation(tmp_path, lib):
    """dcws_set_int8: the kernel's int8 matrix layers against subnoise/quant.py's emulation (weights per output
    channel, activations per frame): the same up to rounding ties of the activations; clearly not the float model."""
    import copy
    from subnoise.export_stream import export
    from subnoise.kernel_stream import StreamKernel
    from subnoise.quant import apply_act_quant, quantize_weights_
    m = _model(d_model=96, ff_dim=192, trunc_head=True, join_head=True)
    mq = copy.deepcopy(m)
    quantize_weights_(mq)
    blob = tmp_path / "q.dcws"
    export(mq, str(blob))
    apply_act_quant(mq)
    k = StreamKernel(str(blob), lib)
    fast = k.set_int8(True)
    if lib == "opt":
        import os
        fl = next((ln.split() for ln in open("/proc/cpuinfo") if ln.startswith("flags")), [])
        has = "avx_vnni" in fl or ("avx512_vnni" in fl and "avx512vl" in fl)    # AVX-VNNI or AVX-512 VNNI + VL
        assert fast == (has and os.environ.get("DCWS_ISA") in (None, "vnni512"))
    x = np.abs(np.random.default_rng(3).normal(size=(2, 333, 3))).astype(np.float32)
    with torch.no_grad():
        lq = mq(torch.from_numpy(x)[None], return_aux=True)[0][0].numpy()
        lf = m(torch.from_numpy(x)[None], return_aux=True)[0][0].numpy()
    for blk in (1, 16):
        lp, _, _ = k.run_aux(x.transpose(1, 0, 2), block=blk)
        d = np.abs(lp - lq)
        assert d.mean() < 2e-3 and np.percentile(d, 99.9) < 0.05, (d.mean(), d.max())
        assert (lp.argmax(1) == lq.argmax(1)).mean() > 0.99
    assert np.abs(lf - lq).mean() > 5 * np.abs(lp - lq).mean()     # the emulation is not the float model
    k.set_int8(False)
    lp, _, _ = k.run_aux(x.transpose(1, 0, 2), block=16)
    assert np.abs(lp - mq.__class__.forward(mq, torch.from_numpy(x)[None]) [0].detach().numpy()).max() < 10   # runs


@pytest.mark.parametrize("lib", ["opt", "generic"] + SSE)
@pytest.mark.parametrize("heads", [6, 4, 3])
def test_attn8_matches_emulation(tmp_path, lib, heads):
    """dcws_set_attn8: the kernel's int8 attention against subnoise/quant.attn_int8 (float matrix layers, head widths
    16 / 24 / 32): the same up to float rounding, far closer than the float attention; a channel keeps the mode it was
    opened with; the float path stays as before."""
    import copy
    from subnoise.export_stream import export
    from subnoise.kernel_stream import StreamKernel
    m = _model(d_model=96, ff_dim=192, n_heads=heads, trunc_head=True, join_head=True)
    blob = tmp_path / "a.dcws"
    export(m, str(blob))
    mq = copy.deepcopy(m)
    for mod in mq.modules():
        if isinstance(mod, torch.nn.MultiheadAttention):
            mod.fake_quant_attn = 8
    x = np.abs(np.random.default_rng(3).normal(size=(2, 333, 3))).astype(np.float32)
    with torch.no_grad():
        lq = mq(torch.from_numpy(x)[None], return_aux=True)[0][0].numpy()
    k = StreamKernel(str(blob), lib)
    lf, _, _ = k.run_aux(x.transpose(1, 0, 2), block=16)
    k.set_attn8(True)
    for blk in (1, 16):
        lp, _, _ = k.run_aux(x.transpose(1, 0, 2), block=blk)
        d = np.abs(lp - lq)
        assert d.mean() < 1e-4 and d.max() < 1e-2, (d.mean(), d.max())
        assert np.abs(lf - lq).mean() > 5 * d.mean()
    k.set_attn8(False)
    lf2, _, _ = k.run_aux(x.transpose(1, 0, 2), block=16)
    assert np.array_equal(lf, lf2)


def test_int8_many_channels_then_more_rows(tmp_path):
    """int8 matrix layers over 1, then 4, then 16 channels per call in one thread (the row-scale buffer grows with
    the rows, not only with rows x width): each channel as when run alone."""
    from subnoise.export_stream import export
    from subnoise.kernel_stream import StreamKernel
    m = _model(d_model=96, ff_dim=192, trunc_head=True, join_head=True)
    blob = tmp_path / "m.dcws"
    export(m, str(blob))
    k = StreamKernel(str(blob), "opt")
    k.set_int8(True)
    rng = np.random.default_rng(5)
    xs = [np.abs(rng.normal(size=(300 + 13 * i, 2, 3))).astype(np.float32) for i in range(16)]
    alone = [k.run(x, block=16)[0] for x in xs[:4]]
    for n in (1, 4, 16):
        out = k.run_multi(xs[:n], block=16)
        for i in range(min(n, 4)):
            assert np.allclose(out[i][0][:len(alone[i])], alone[i], atol=1e-4)
