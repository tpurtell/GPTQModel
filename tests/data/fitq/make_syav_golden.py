# SPDX-License-Identifier: Apache-2.0
"""Regenerate tests/data/fitq/mc_fitq_syav_golden.json (FITQ SyAv codes t2 / t2p5 / t3).

    python tests/data/fitq/make_syav_golden.py --fitq-src <clone of github.com/Morrowmake/fitq> [--out FILE]

Needs a CUDA device and a FITQ source tree (FITQ JIT-builds its own kernels into its cache; nothing is installed).
The encode goldens are the states of FITQ's reference SyAv kernel (pm_viterbi.cu, PMCode kernel "generic") through
FITQ's tail-biting two-pass rule (pmvit.PMCode._encode: pass 1 on the sequence rolled by n/2 from a free start, pass
2 from and to the overlap group), asserted equal to FITQ's fast fused kernel (syav_fused.cu). FITQ's float64 CPU
reference (pmvit.beam_ref) agrees except where two paths tie in real arithmetic and only the fp32 sums the kernels
compare separate them. The decode goldens are the FORMAT.md 6.8 streams in the MC tile order (the stream order,
docs/exl3-fitq-layout.md 3.3).
"""
import argparse
import base64
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F

KEEPS = {"t2": (64, 2048), "t2p5": (64, 512), "t3": (64, 128)}
RATES = {"t2": 2.0, "t2p5": 2.5, "t3": 3.0}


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


def fixtures() -> torch.Tensor:
    g = torch.Generator().manual_seed(20261211)
    return torch.cat([torch.randn(5, 64, 4, generator=g), torch.randn(1, 64, 4, generator=g) * 3.0,
                      torch.zeros(1, 64, 4), torch.full((1, 64, 4), 0.5)]).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitq-src", required=True)
    ap.add_argument("--fitq-commit", default="unknown", help="recorded when the source tree has no git")
    ap.add_argument("--out", default=str(Path(__file__).with_name("mc_fitq_syav_golden.json")))
    a = ap.parse_args()
    src = Path(a.fitq_src).resolve()
    try:
        commit = subprocess.run(["git", "-C", str(src), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
    except OSError:
        commit = ""
    commit = commit or a.fitq_commit
    gold = {"fitq_commit": commit, "decode": {}, "encode": {}}

    for name in ("t2", "t2p5", "t3"):
        code = {"t2": F.T2, "t2p5": F.T2P5, "t3": F.T3}[name]
        words = torch.tensor(xorshift(code.words), dtype=torch.int64)
        tile = F._words_to_trellis(F.interleave_words(words, code))
        gold["decode"][code.name] = {
            "fitq_words_hex": [f"{w:08X}" for w in words.tolist()],
            "tile_int16_b64": b64(tile),
            "q_u8_b64": b64(F.decode_fitq_words(words, code)),
        }

    sys.path.insert(0, str(src))
    from fitq.convert.enc.pmvit import PMCode

    X = fixtures()
    gold["encode"]["x_f32_b64"] = b64(X)
    for name, keeps in KEEPS.items():
        code = {"t2": F.T2, "t2p5": F.T2P5, "t3": F.T3}[name]
        spec_path = src / "fitq" / "format" / "specs" / name / "spec.py"
        spec_mod = importlib.util.spec_from_file_location(f"fitq_spec_{name}", spec_path)
        spec = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(spec)
        for keep in keeps:
            reference = PMCode.from_spec(spec, RATES[name], keep, code.unit, code.centre, kernel="generic")
            fast = PMCode.from_spec(spec, RATES[name], keep, code.unit, code.centre)
            ref = reference._encode(X.cuda(), keep, None).cpu()
            assert torch.equal(ref, fast._encode(X.cuda(), keep, None).cpu())
            assert F.check_tailbiting(ref, code)
            gold["encode"][f"{code.name}_keep{keep}"] = b64(ref)
            print(name, keep, "done", flush=True)
    Path(a.out).write_text(json.dumps(gold, indent=1) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
