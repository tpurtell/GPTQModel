# SPDX-License-Identifier: Apache-2.0
"""Regenerate tests/data/fitq/mc_fitq_golden.json.

    python tests/data/fitq/make_golden.py --fitq-src <FITQ 2.0-dev tree (dev 69de9c4)> [--out FILE]

Needs a CUDA device (the encode goldens are the states of the vendored FITQ pmsplit *reference* kernel) and a
FITQ 2.0-dev source tree (the plain8 goldens come from FITQ 2.0's own Plain8Quantizer with FP32 row scales and its
ldlq, run on the CPU; nothing of FITQ is built or installed). The decode goldens are the FORMAT.md 6.8 streams
repacked in the MC tile order.
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F


def b64(t: torch.Tensor) -> str:
    return base64.b64encode(t.detach().cpu().contiguous().numpy().tobytes()).decode()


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
    ap.add_argument("--fitq-src", required=True)
    ap.add_argument("--out", default=str(Path(__file__).with_name("mc_fitq_golden.json")))
    a = ap.parse_args()
    gold = {"fitq_commit": "ba9646c", "plain8_fitq_commit": "69de9c4", "decode": {}, "encode": {}, "plain8": {}}

    for bits in (4, 6):
        words = torch.tensor(xorshift(8 * bits), dtype=torch.int64)
        tile = F._words_to_trellis(F.interleave_words(words, F.FITQP_CODES[bits]))
        gold["decode"][F.FITQP_CODES[bits].name] = {
            "fitq_words_hex": [f"{w:08X}" for w in words.tolist()],
            "tile_int16_b64": b64(tile),
            "q_u8_b64": b64(F.decode_fitq_words(words, F.FITQP_CODES[bits])),
        }
    u = torch.tensor([w & 0xFF for w in xorshift(256)], dtype=torch.uint8)
    gold["decode"]["fitq_plain8"] = {"tile_int16_b64": b64(u.view(torch.int16)),
                                     "q_i16_b64": b64(u.to(torch.int16) - 128)}

    g = torch.Generator().manual_seed(20261208)
    X = torch.cat([torch.randn(5, 64, 4, generator=g), torch.randn(1, 64, 4, generator=g) * 3.0,
                   torch.zeros(1, 64, 4), torch.full((1, 64, 4), 0.5)]).contiguous()
    gold["encode"]["x_f32_b64"] = b64(X)
    for bits in (4, 6):
        for keep in (64, 1024):
            ref = F.encode_tiles(X.cuda(), F.FITQP_CODES[bits], keep, reference=True)
            fast = F.encode_tiles(X.cuda(), F.FITQP_CODES[bits], keep)
            assert torch.equal(ref, fast) and F.check_tailbiting(ref)
            gold["encode"][f"{F.FITQP_CODES[bits].name}_keep{keep}"] = b64(ref)

    sys.path.insert(0, a.fitq_src)
    from fitq.convert.quantizers import Plain8Quantizer
    from fitq.convert.rounding import ldlq

    g = torch.Generator().manual_seed(8)
    n_out, n_in, damp = 48, 256, 0.01
    W = torch.randn(n_out, n_in, generator=g) * torch.rand(n_out, 1, generator=g).add(0.05)
    W[5] = 0.0
    A = torch.randn(n_in, n_in, generator=g)
    acts = torch.randn(4 * n_in, n_in, generator=g) @ (A * torch.linspace(0.05, 2.0, n_in)) / n_in ** 0.5
    H = (acts.T @ acts) / acts.shape[0]
    q0 = Plain8Quantizer("gold", fp32_scales=True)
    q0.fit(W, None)
    q0.fit_group(W, 0)
    Q0 = q0.quantize(W, 0)
    q1 = Plain8Quantizer("gold", fp32_scales=True)
    Q1 = ldlq(W, H, q1, damp=damp, lazy=128, what="gold")
    gold["plain8"] = {
        "shape": [n_out, n_in], "damp": damp, "w_f32_b64": b64(W), "h_f32_b64": b64(H),
        "round_u8_b64": b64(q0._u8), "round_s_f32_b64": b64(q0.s.float()), "round_q_f32_b64": b64(Q0),
        "ldlq_u8_b64": b64(q1._u8), "ldlq_s_f32_b64": b64(q1.s.float()), "ldlq_q_f32_b64": b64(Q1),
    }
    # The same matrix times 2^-110: all row scales but the zero row's lie below 1e-30, where FITQ 2.0's refit takes its
    # ratio to the old scale against 1e-30 (`s_old.clamp_min(1e-30)`).
    q2 = Plain8Quantizer("gold", fp32_scales=True)
    Q2 = ldlq(W * 2.0 ** -110, H, q2, damp=damp, lazy=128, what="gold")
    gold["plain8_tiny"] = {"scale": "2^-110", "ldlq_u8_b64": b64(q2._u8), "ldlq_s_f32_b64": b64(q2.s.float()),
                           "ldlq_q_f32_b64": b64(Q2)}
    Path(a.out).write_text(json.dumps(gold, indent=1) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
