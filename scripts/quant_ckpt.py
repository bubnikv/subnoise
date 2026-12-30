"""Write an int8-emulating copy of a checkpoint (subnoise/quant.py): matrix-layer weights quantised per output
channel; with --act-bits the per-frame activation quantisation is emulated at load (ModelConfig.fake_quant_act).

    python -I scripts/quant_ckpt.py checkpoints/q7_m1b_trunc_join/best.pt checkpoints/q7_m1b_trunc_join_w8a8/best.pt
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--w-bits", type=int, default=8)
    ap.add_argument("--act-bits", type=int, default=8, help="0: weights only")
    ap.add_argument("--attn-bits", type=int, default=0, help="> 0: also the attention products (quant.attn_int8)")
    a = ap.parse_args()
    from subnoise.config import ModelConfig
    from subnoise.model import NarrowConformer
    from subnoise.quant import quantize_weights_
    ck = torch.load(a.src, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in ck["cfg"].items()
                         if k in ModelConfig.__dataclass_fields__})
    m = NarrowConformer(cfg)
    m.load_state_dict(ck["model"])
    n = quantize_weights_(m, a.w_bits)
    ck["model"] = m.state_dict()
    ck["cfg"] = dict(ck["cfg"], fake_quant_act=a.act_bits, fake_quant_attn=a.attn_bits)
    ck.pop("opt", None)
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, a.dst)
    print(f"{n} matrix layers quantised to {a.w_bits} bits, activations {a.act_bits or 'float'} -> {a.dst}")


if __name__ == "__main__":
    main()
