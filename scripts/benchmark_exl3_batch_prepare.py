# SPDX-License-Identifier: Apache-2.0
"""Compare EXL3 prepare modes on captured same-shape [(native_weight, {H, count})] files.

Each input is a torch.save list of real projections and their undamped FP32 X.T @ X.
Use e.g. python scripts/benchmark_exl3_batch_prepare.py gate_up.pt down.pt --batch 4
"""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as Q


def _scores(items, outputs, args):
    rows = []
    for (weight, hessian, _), (_, _, packed), a in zip(items, outputs, args):
        if a["q_fallback"]:
            raise RuntimeError("expected a calibrated expert")
        code = Q.codebook_for_quant_args(a)
        decoded = code.reconstruct(packed, device=weight.device).double()
        w = weight.double()
        h = hessian.double()
        delta = decoded - w
        h_err = (delta * (h @ delta)).sum() / (w * (h @ w)).sum()
        nmse = delta.square().sum() / w.square().sum()
        if not torch.isfinite(h_err + nmse):
            raise RuntimeError("nonfinite expert error")
        rows.append(dict(scale=a["g_scale"], h_err=h_err.item(), nmse=nmse.item()))
    return rows


def _trial(items, codebook, bits, options):
    device = items[0][0].device
    args = [dict(K=bits, codebook=codebook, seed=787, devices=[device], apply_out_scales=None,
                 sigma_reg=0.025, **options) for _ in items]
    entries = [(w.clone(), dict(H=h.clone(), count=count, single_use=True, finalized=False), a)
               for (w, h, count), a in zip(items, args)]
    events = []
    search = Q._search_scales

    def timed_search(*args, **kwargs):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        scales = search(*args, **kwargs)
        end.record()
        events.append((start, end))
        return scales

    with patch.object(Q, "_search_scales", timed_search):
        torch.cuda.current_stream().synchronize()
        start = time.perf_counter()
        outputs = Q.quantize_trellis_many(entries, max_batch=len(items))
        torch.cuda.current_stream().synchronize()
        elapsed = (time.perf_counter() - start) * 1000
    return elapsed, sum(s.elapsed_time(e) for s, e in events), outputs, args


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    cli = parser.parse_args()
    if cli.batch < 2 or cli.repeats < 1:
        parser.error("need at least two projections and one repetition")
    variants = {
        "gss": {},
        "gss_fp64": dict(batch_ldl=True),
        "fast": dict(g_scale_mode="fast_batch"),
        "fast_drift": dict(g_scale_mode="fast_batch", ldlq_drift=True),
        "fast_fp64": dict(g_scale_mode="fast_batch", batch_ldl=True),
    }
    print(json.dumps(dict(torch=torch.__version__, device=torch.cuda.get_device_name(), batch=cli.batch)))
    for path in cli.captures:
        raw = torch.load(path, weights_only=True, map_location="cpu", mmap=True)[:cli.batch]
        items = [(w.T.contiguous().float().cuda(), data["H"].float().cuda(), data["count"]) for w, data in raw]
        if len(items) != cli.batch or len({w.shape for w, _, _ in items}) != 1:
            parser.error("expected a full same-shape batch")
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        for codebook in ("mcg", "mul1"):
            for bits in (2, 3):
                results = {name: [] for name in variants}
                for rep in range(cli.repeats + 1):
                    for name in (variants if rep % 2 == 0 else reversed(variants)):
                        elapsed, search, outputs, args = _trial(items, codebook, bits, variants[name])
                        if rep:
                            results[name].append((elapsed, search))
                        if rep == cli.repeats:
                            wall_ms, search_ms = map(statistics.median, zip(*results[name]))
                            print(json.dumps(dict(capture=path.name, sha256=digest, shape=list(items[0][0].shape),
                                                  codebook=codebook, K=bits, variant=name, wall_ms=wall_ms,
                                                  search_ms=search_ms, trials_ms=results[name],
                                                  scores=_scores(items, outputs, args))), flush=True)
                        del outputs, args


if __name__ == "__main__":
    main()
