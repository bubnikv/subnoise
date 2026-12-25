"""The fused C kernel (engine/kernel/build.sh) against PyTorch on an exported subnoise model."""
import numpy as np
import pytest
import torch

from subnoise.kernel import LIB

pytestmark = pytest.mark.skipif(not LIB.exists(), reason="libdcwn.so not built (engine/kernel/build.sh)")


def test_exported_model_matches_pytorch(tmp_path):
    from subnoise.config import ModelConfig
    from subnoise.decode import greedy_decode
    from subnoise.export_blob import blob_tensors, write_blob
    from subnoise.kernel import FusedKernel
    from subnoise.model import NarrowConformer
    torch.manual_seed(0)
    m = NarrowConformer(ModelConfig()).eval()
    for p in m.parameters():                       # beyond init: non-trivial norms and biases
        p.data += 0.05 * torch.randn_like(p)
    blob = tmp_path / "m.dcwn"
    write_blob(str(blob), blob_tensors(m), "0" * 64)
    k = FusedKernel(blob)
    with pytest.raises(RuntimeError):
        FusedKernel(blob, verify=True)             # not e04's model: refused when pinned
    rng = np.random.default_rng(1)
    for T in (801, 333):
        x = np.abs(rng.normal(1.0, 1.0, (T, 3))).astype(np.float32)
        with torch.no_grad():
            ref = m(torch.from_numpy(x[None, None])).numpy()[0]
        for isa in ("generic", "sse", "avx2"):
            out = k(x, isa)
            assert out.shape == ref.shape
            assert np.abs(out - ref).max() < 1e-3, isa
            assert greedy_decode(out) == greedy_decode(ref)


def test_key_state_head(tmp_path):
    from subnoise.config import ModelConfig
    from subnoise.export_blob import blob_tensors, write_blob
    from subnoise.kernel import FusedKernel
    from subnoise.model import NarrowConformer
    torch.manual_seed(1)
    m = NarrowConformer(ModelConfig(aux_heads=True)).eval()
    for p in m.parameters():
        p.data += 0.05 * torch.randn_like(p)
    blob = tmp_path / "k.dcwn"
    write_blob(str(blob), blob_tensors(m), "0" * 64)
    k = FusedKernel(blob)
    assert k.has_key
    x = np.abs(np.random.default_rng(2).normal(1.0, 1.0, (801, 3))).astype(np.float32)
    with torch.no_grad():
        lp, kl, _ = m(torch.from_numpy(x[None, None]), return_aux=True)
    for isa in ("generic", "sse", "avx2"):
        out, key = k(x, isa, with_key=True)
        assert np.abs(out - lp[0].numpy()).max() < 1e-3                  # the CTC output untouched
        assert np.abs(key - torch.sigmoid(kl[0]).numpy()).max() < 1e-4
    blob0 = tmp_path / "n.dcwn"                                          # a model without the head: zeros
    write_blob(str(blob0), blob_tensors(NarrowConformer(ModelConfig()).eval()), "0" * 64)
    k0 = FusedKernel(blob0)
    assert not k0.has_key and not k0(x, with_key=True)[1].any()


def test_rejects_other_shapes():
    from subnoise.config import ModelConfig
    from subnoise.export_blob import blob_tensors
    from subnoise.model import NarrowConformer
    with pytest.raises(ValueError):
        blob_tensors(NarrowConformer(ModelConfig(d_model=128, ff_dim=256)))


def test_rejects_options_the_window_kernel_does_not_implement():
    import pytest
    from subnoise.config import ModelConfig
    from subnoise.export_blob import blob_tensors
    from subnoise.model import NarrowConformer
    for kw in (dict(frontend_norm="batch"), dict(pos_enc="rel"), dict(attn_left=100, attn_right=17),
               dict(edge_taper=10), dict(conv_kernel=31)):
        with pytest.raises(ValueError):
            blob_tensors(NarrowConformer(ModelConfig(**kw)).eval())
    blob_tensors(NarrowConformer(ModelConfig()).eval())        # e04's graph still exports
