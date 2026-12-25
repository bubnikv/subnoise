"""Training-only additions: the element head (CWformer's element CTC) and its targets; off by default."""
import torch

from subnoise.config import CHARS, ModelConfig
from subnoise.model import N_ELEM, NarrowConformer, element_targets


def _idx(s):
    return [CHARS.index(c) for c in s]


def test_element_targets():
    # C -.-.  Q --.-  |  T -
    assert element_targets(_idx("CQ T")) == [2, 1, 2, 1, 3, 2, 2, 1, 2, 4, 2]
    assert element_targets(_idx("E")) == [1]
    assert element_targets(_idx(" E ")) == [1]          # edge spaces dropped


def test_element_head_off_by_default_and_shapes():
    assert ModelConfig().elem_head is False
    m = NarrowConformer(ModelConfig(aux_heads=True, elem_head=True)).eval()
    x = torch.randn(2, 1, 801, 3)
    lp, key, snr, elem = m(x, return_aux=True, return_elem=True)
    assert lp.shape[:2] == elem.shape[:2] == key.shape and elem.shape[-1] == N_ELEM
    assert torch.allclose(elem.exp().sum(-1), torch.ones_like(key), atol=1e-5)
    # the deployed outputs do not depend on the element head
    assert torch.equal(m(x), lp)


def test_checkpoint_without_element_head_loads():
    old = NarrowConformer(ModelConfig(aux_heads=True)).state_dict()
    m = NarrowConformer(ModelConfig(aux_heads=True, elem_head=True))
    missing, unexpected = m.load_state_dict(old, strict=False)
    assert not unexpected and all(k.startswith("aux_elem") for k in missing)
