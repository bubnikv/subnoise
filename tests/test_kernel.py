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


def test_rejects_other_shapes():
    from subnoise.config import ModelConfig
    from subnoise.export_blob import blob_tensors
    from subnoise.model import NarrowConformer
    with pytest.raises(ValueError):
        blob_tensors(NarrowConformer(ModelConfig(d_model=128, ff_dim=256)))
