# SPDX-License-Identifier: Apache-2.0
"""Encode time and error of the FITQ codes on fixed inputs.

    python scripts/benchmark_fitq_codes.py [--bits 3 3.5 4] [--keep 2048] [--workers 1 2] [--json FILE]

Three parts per code, each with a checksum of the packed output, so that two builds can be compared byte for byte:

  - `gaussian`: the mean squared error of the tile encoder on a fixed set of Gaussian tiles of unit variance, in dB above the
    rate-distortion bound 2^(-2K);
  - `projections`: one 16-expert group in the shapes of a routed expert (two projections [512, 2048] that share a Hessian,
    then one [2048, 512]) through `quantize_projections` in batches of 32, as the encoder tool does it. `--workers` encode
    streams run groups at the same time. Time per matrix is wall time over all matrices, the median of `--repeats` runs;
  - `error`: the Hessian-weighted relative error, mean over the matrices.

The inputs come from CPU generators with fixed seeds: weights with a spread of row and column scales, Hessians of correlated
activations. They are the same on every machine with the same torch version (their checksum is printed too).
"""
import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import threading
import time

import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F
from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq_q
from gptqmodel.utils.glm5_core import quantize_projections


SUFFIXES = ("trellis", "suh", "svh", "fitq", "fitq_srow")


def checksum(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def hessian(width, generator, rows=4096):
    factors = torch.randn(width, 64, generator=generator)
    x = torch.randn(rows, 64, generator=generator) @ factors.T + torch.randn(rows, width, generator=generator) * 2.0
    x *= torch.exp(torch.randn(width, generator=generator) * 0.5)
    return {"H": x.T @ x, "count": rows, "finalized": False}


def weight(outputs, inputs, generator):
    w = torch.randn(outputs, inputs, generator=generator) * 0.02
    w *= torch.exp(torch.randn(outputs, 1, generator=generator) * 0.4) * torch.exp(torch.randn(1, inputs, generator=generator) * 0.2)
    return w.to(torch.bfloat16)


def group(experts, device):
    """[(stage, rotation, [(weight, hessian)])] of one expert group."""
    g = torch.Generator().manual_seed(787)
    first, second = [], []
    for _ in range(experts):
        h = hessian(2048, g)
        h["H"] = h["H"].to(device)
        first += [(weight(512, 2048, g).to(device), h), (weight(512, 2048, g).to(device), h)]
    for _ in range(experts):
        h = hessian(512, g)
        h["H"] = h["H"].to(device)
        second.append((weight(2048, 512, g).to(device), h))
    return [((2048, 128), first), ((128, 128), second)]


def encode_group(stages, bits, keep, device):
    out = []
    for rotation, items in stages:
        out += quantize_projections(items, bits=bits, codebook="fitq", device=device, rotation=rotation, fitq_keep=keep, max_batch=32)
    return out


def run(stages, bits, keep, device, workers, groups):
    """Seconds for `groups` groups on `workers` streams, and the first group's result."""
    results, errors, todo = [None] * groups, [], list(range(groups))
    lock = threading.Lock()

    def work():
        try:
            with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream(device)):
                while True:
                    with lock:
                        if not todo:
                            return
                        index = todo.pop(0)
                    results[index] = encode_group(stages, bits, keep, device)
                    torch.cuda.current_stream(device).synchronize()
        except BaseException as error:
            errors.append(error)
    threads = [threading.Thread(target=work) for _ in range(workers)]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    seconds = time.perf_counter() - start
    if errors:
        raise errors[0]
    return seconds, results[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=float, nargs="+", default=[3, 3.5, 4])
    ap.add_argument("--keep", type=int, nargs="+", help="beam widths; each code's default without it")
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--groups", type=int, default=4, help="groups per timed run")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tiles", type=int, default=4096)
    ap.add_argument("--json")
    a = ap.parse_args()
    device = "cuda:0"
    fraction = float(os.environ.get("MEM_FRACTION", 0))
    if fraction:
        torch.cuda.set_per_process_memory_fraction(fraction, 0)

    stages = group(a.experts, device)
    matrices = sum(len(items) for _, items in stages)
    x = torch.randn(a.tiles, 64, 4, generator=torch.Generator().manual_seed(35))
    print("device", torch.cuda.get_device_name(0), "torch", torch.__version__, "inputs",
          checksum([x] + [t for _, items in stages for w, h in items for t in (w, h["H"])]), flush=True)
    rows = []
    for bits in a.bits:
        bits = int(bits) if bits == int(bits) else bits
        code = F.code_for_width(bits)
        for keep in a.keep or [code.default_keep]:
            row = {"code": code.name, "bits": bits, "keep": keep}
            tiles = fitq_q if isinstance(code, fitq_q.QCode) else F
            states = tiles.encode_tiles(x.to(device), code, keep)
            q = tiles.qbytes_to_values(tiles.states_to_qbytes(states, code), code)
            mse = float((x.to(device) - q).double().square().mean())
            row |= {"gaussian_mse": mse, "gaussian_db_above_bound": 10 * math.log10(mse * 4.0 ** bits), "gaussian_sum": checksum([states])}
            encode_group(stages, bits, keep, device)                     # first use: allocations
            for workers in a.workers:
                runs = [run(stages, bits, keep, device, workers, a.groups) for _ in range(a.repeats)]
                row[f"ms_per_matrix_w{workers}"] = statistics.median(s for s, _ in runs) / (a.groups * matrices) * 1e3
                out = runs[-1][1]
                found = {checksum([packed[name] for packed, _, _ in result for name in SUFFIXES]) for _, result in runs}
                if len(found) != 1 or row.setdefault("packed_sum", next(iter(found))) not in found:
                    sys.exit(f"{code.name}: runs differ: {found} {row['packed_sum']}")
            row["hessian_relative_error"] = statistics.fmean(m["hessian_weighted_relative_error"] for _, m, _ in out)
            rows.append(row)
            print(json.dumps(row), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
