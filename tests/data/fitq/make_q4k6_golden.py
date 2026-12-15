# SPDX-License-Identifier: Apache-2.0
"""Regenerate tests/data/fitq/mc_fitq_q4k6_golden.json (CPU only).

    python tests/data/fitq/make_q4k6_golden.py [--out FILE]

`decode`: packed tiles [8, 8, 96] of fitq_q4k6 (docs/exl3-fitq-layout.md section 3.2) with their 256 codes per tile, the
row scales and the rotated matrix they decode to. Tile 0 is the xorshift32 stream of FITQ FORMAT.md 6.8, tile 1 all
zeros, tile 2 all ones, tile 3 reaches each byte lane's largest code at phase 3 and 0, the rest is random. `encode`: targets
and the states of the torch reference beam.
"""
import argparse
import base64
import json
from pathlib import Path

import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F
from gptqmodel.exllamav3.modules.quant.exl3_lib.fitq_q import coarse_word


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


def extreme_words(code):
    """FITQ stream words whose steps 4j + 3 (window == coarse word j) decode to the largest code byte lane j % 4 can
    reach at that phase (j < 8), then to 0. Byte lane v depends on the low 8 (v + 1) state bits, so lane 0 has 256 cases
    and stays below q_max; lanes 2 and 3 reach it."""
    x = torch.arange(1 << 22, dtype=torch.int64) * 1021 & F.M32
    coarse, fine = [], []
    for j in range(16):
        lane = (coarse_word(x, 3, code.coarse) >> (8 * (j % 4))) & 0xFF
        hit = (lane == (lane.max() if j < 8 else 0)).nonzero()[:, 0]
        coarse.append(int(x[hit[(j // 4) * 5 % len(hit)]]))
        fine += [F.M32 if j < 8 else 0] * 2
    return coarse + fine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("mc_fitq_q4k6_golden.json")))
    a = ap.parse_args()
    code = F.Q4K6
    g = torch.Generator().manual_seed(20261215)

    words = torch.randint(0, 1 << 32, (8, 8, code.words), generator=g, dtype=torch.int64)
    words[0, 0] = torch.tensor(xorshift(code.words))
    words[0, 1], words[0, 2] = 0, F.M32
    words[0, 3] = torch.tensor(extreme_words(code))
    trellis = F._words_to_trellis(F.interleave_words(words, code))
    srow = (torch.rand(128, generator=g) * 0.05 + 1e-3).to(torch.float16)
    q = F.decode_tiles(trellis, code)
    gold = {"code": code.name, "marker": code.code_id, "centre": code.centre, "unit_f32_hex": f"{code.unit_bits:08X}",
            "decode": {"shape": list(trellis.shape), "fitq_words_tile0_hex": [f"{w:08X}" for w in words[0, 0].tolist()],
                       "trellis_i16_b64": b64(trellis), "q_u8_b64": b64(q.to(torch.uint8)), "srow_f16_b64": b64(srow),
                       "rotated_f32_b64": b64(F.reconstruct_rotated(trellis, srow, code))}}

    X = torch.cat([torch.randn(5, 64, 4, generator=g), torch.randn(1, 64, 4, generator=g) * 3.0,
                   torch.zeros(1, 64, 4), torch.full((1, 64, 4), 0.5)]).contiguous()
    gold["encode"] = {"x_f32_b64": b64(X)}
    for keep in (64, 1024):
        gold["encode"][f"keep{keep}"] = b64(F.encode_tiles(X, code, keep))
    Path(a.out).write_text(json.dumps(gold, indent=1) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
