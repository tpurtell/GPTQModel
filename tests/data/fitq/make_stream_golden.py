# SPDX-License-Identifier: Apache-2.0
"""Regenerate tests/data/fitq/mc_<code>_golden.json of a stream-order code (CPU only).

    python tests/data/fitq/make_stream_golden.py fitq_q2k3p5 [--out FILE]

`decode`: packed tiles [k, 8, 16 K] (docs/exl3-fitq-layout.md section 3.6) with their 256 codes per tile, the row scales
and the rotated matrix they decode to. Tile 0 is the xorshift32 stream of FITQ FORMAT.md 6.8, tile 1 all zeros,
tile 2 all ones, the rest is random. `encode`: targets and the states of the torch reference search.
"""
import argparse
import base64
import json
from pathlib import Path

import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F
from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq_stream as S


def b64(t: torch.Tensor) -> str:
    return base64.b64encode(t.detach().contiguous().numpy().tobytes()).decode()


def xorshift(n):
    x, out = 0x12345678, []
    for _ in range(n):
        x ^= (x << 13) & F.M32
        x ^= x >> 17
        x ^= (x << 5) & F.M32
        out.append(x)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("code", choices=[code.name for code in F.CODES_BY_ID.values() if isinstance(code, S.StreamCode)])
    ap.add_argument("--out")
    a = ap.parse_args()
    code = next(code for code in F.CODES_BY_ID.values() if code.name == a.code)
    out = a.out or str(Path(__file__).with_name(f"mc_{code.name}_golden.json"))
    g = torch.Generator().manual_seed(20261217)

    words = torch.randint(0, 1 << 32, (8 if code is F.Q2K3P5 else 2, 8, code.words), generator=g, dtype=torch.int64)
    words[0, 0] = torch.tensor(xorshift(code.words))
    words[0, 1], words[0, 2] = 0, F.M32
    trellis = F._words_to_trellis(words)
    srow = (torch.rand(128, generator=g) * 0.05 + 1e-3).to(torch.float16)
    q = F.decode_tiles(trellis, code)
    gold = {"code": code.name, "marker": code.code_id, "centre": code.centre, "unit_f32_hex": f"{code.unit_bits:08X}",
            "decode": {"shape": list(trellis.shape), "words_tile0_hex": [f"{w:08X}" for w in words[0, 0].tolist()],
                       "trellis_i16_b64": b64(trellis), "q_u8_b64": b64(q.to(torch.uint8)), "srow_f16_b64": b64(srow),
                       "rotated_f32_b64": b64(F.reconstruct_rotated(trellis, srow, code))}}

    X = torch.cat([torch.randn(5, 64, 4, generator=g), torch.randn(1, 64, 4, generator=g) * 3.0,
                   torch.zeros(1, 64, 4), torch.full((1, 64, 4), 0.5)]).contiguous()
    gold["encode"] = {"x_f32_b64": b64(X)}
    for keep in (64, 1024):
        gold["encode"][f"keep{keep}"] = b64(S.encode_tiles(X, code, keep))
    Path(out).write_text(json.dumps(gold, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
