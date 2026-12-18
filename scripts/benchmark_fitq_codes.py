# SPDX-License-Identifier: Apache-2.0
"""Encode time and error of the FITQ codes on fixed inputs.

    python scripts/benchmark_fitq_codes.py --real-experts DIR --workers 1 --groups 1 --json result.json
    python scripts/benchmark_fitq_codes.py [--bits 3 3.5 4 6 8] [--keep 2048] [--shapes expert core] [--workers 1 2] [--json FILE]

Three parts per code, each with a checksum of the packed output, so that two builds can be compared byte for byte:

  - `gaussian`: the mean squared error of the tile encoder on a fixed set of Gaussian tiles of unit variance, in dB above the
    rate-distortion bound 2^(-2K);
  - `projections`, the median wall time of `--repeats` runs per matrix and per million weights, in one or both shapes:
    `expert` is a 16-expert group in the shapes of a routed expert (two projections [512, 2048] that share a Hessian, then
    one [2048, 512]) through `quantize_projections` in batches of 32, as the encoder tool does it, with `--workers` encode
    streams that run groups at the same time;
    `core` is the core of one linear-attention layer (attention [8192, 2048], [4096, 2048] and [2048, 4096], the shared
    expert's three), one `quantize_projection` after the other on one stream.
    Without `--shapes`, 6 and 8 bits run `core` and the lower widths `expert`;
  - `error`: the Hessian-weighted relative error, mean over the matrices.

By default all FITQp widths run. With --real-experts, use the layer 20 Qwen4-35B-A3B capture (origin.json and
layer20-experts.safetensors). The frozen beam panel contains rare, median and frequent experts and their raw Hessians.
Every width including plain8 uses this same panel. Only the Gaussian tile test still uses generated data.

Otherwise the inputs come from CPU generators with fixed seeds: weights with a spread of row and column scales, Hessians of correlated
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
from pathlib import Path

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


def real_group(root, device):
    from safetensors import safe_open

    capture = root / "layer20-experts.safetensors"
    origin = json.loads((root / "origin.json").read_text())
    with capture.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != origin["files"][capture.name]:
        raise ValueError(f"capture checksum mismatch: {capture}")
    layer = origin["layers"]["20"]
    experts = layer["chosen"]["beam"]
    stages, names = [], []
    with safe_open(str(capture), framework="pt", device="cpu") as data:
        for stage in ("gate_proj+up_proj", "down_proj"):
            items = []
            parts = stage.split("+")
            rotation = tuple(origin["rotation"][parts[0]])
            for expert in experts:
                key = f"{expert}.{stage}"
                raw = dict(layer["raw"][key], H=data.get_tensor(key + ".H").to(device))
                for part in parts:
                    name = f"{expert}.{part}"
                    names.append(name)
                    items.append((data.get_tensor(name + ".weight").to(device), raw))
            stages.append((rotation, items))
    return stages, names


def core(device):
    """The same list for the core of one linear-attention layer; every stage is one matrix."""
    g = torch.Generator().manual_seed(788)
    attention, gate, out, down = (hessian(width, g, 2 * width) for width in (2048, 2048, 4096, 512))
    for h in (attention, gate, out, down):
        h["H"] = h["H"].to(device)
    return [(rotation, [(weight(outputs, h["H"].shape[0], g).to(device), h)]) for outputs, h, rotation in (
        (8192, attention, (2048, 128)), (4096, attention, (2048, 128)), (2048, out, (128, 128)),
        (512, gate, (2048, 128)), (512, gate, (2048, 128)), (2048, down, (128, 128)))]


def encode_group(stages, bits, keep, device):
    if keep is None:                                                     # plain8 has no beam
        keep = {}
    else:
        keep = {"fitq_keep": keep}
    out = []
    for rotation, items in stages:
        out += quantize_projections(items, bits=bits, codebook="fitq", device=device, rotation=rotation, max_batch=32, **keep)
    return out


def run(stages, bits, keep, device, workers, groups):
    """Seconds for `groups` groups on `workers` streams, and every group's result."""
    results, errors, todo = [None] * groups, [], list(range(groups))
    lock = threading.Lock()

    def work():
        try:
            torch.cuda.set_device(device)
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
    return seconds, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=float, nargs="+", default=sorted(F.FITQP_CODES))
    ap.add_argument("--keep", type=int, nargs="+", help="beam widths; each code's default without it")
    ap.add_argument("--shapes", nargs="+", choices=["expert", "core"])
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2])
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--experts", type=int, default=16)
    source.add_argument("--real-experts", type=Path, help="Qwen4 layer 20 capture directory (expert shape only)")
    ap.add_argument("--groups", type=int, default=4, help="groups per timed run")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tiles", type=int, default=4096)
    ap.add_argument("--json")
    a = ap.parse_args()
    device = "cuda:0"
    fraction = float(os.environ.get("MEM_FRACTION", 0))
    if fraction:
        torch.cuda.set_per_process_memory_fraction(fraction, 0)

    default = lambda bits: ["core" if bits >= 6 else "expert"]
    if min(a.groups, a.repeats, a.experts, a.tiles, *a.workers) < 1:
        ap.error("counts must be positive")
    if a.real_experts:
        if a.shapes and a.shapes != ["expert"]:
            ap.error("--real-experts requires the expert shape")
        a.shapes = ["expert"]
        stages, names = real_group(a.real_experts, device)
        sets = {"expert": stages}
    else:
        wanted = {shape for bits in a.bits for shape in a.shapes or default(bits)}
        sets = {shape: group(a.experts, device) if shape == "expert" else core(device) for shape in sorted(wanted)}
    x = torch.randn(a.tiles, 64, 4, generator=torch.Generator().manual_seed(35))
    inputs = {shape: checksum([t for _, items in stages for w, h in items for t in (w, h["H"])])
              for shape, stages in sets.items()}
    print("device", torch.cuda.get_device_name(0), "torch", torch.__version__, "inputs",
          {"tiles": checksum([x])} | inputs, flush=True)
    rows = []
    for bits in a.bits:
        bits = int(bits) if bits == int(bits) else bits
        code = F.code_for_width(bits)
        beams = [None] if code is F.PLAIN8 else a.keep or [code.default_keep]
        for keep in beams:
            row = {"code": code.name, "bits": bits, "keep": keep}
            if keep is not None:
                tiles = fitq_q if isinstance(code, fitq_q.QCode) else F
                states = tiles.encode_tiles(x.to(device), code, keep)
                q = tiles.qbytes_to_values(tiles.states_to_qbytes(states, code), code)
                mse = float((x.to(device) - q).double().square().mean())
                row |= {"gaussian_mse": mse, "gaussian_db_above_bound": 10 * math.log10(mse * 4.0 ** bits), "gaussian_sum": checksum([states])}
            for shape in a.shapes or default(bits):
                stages = sets[shape]
                matrices, weights = sum(len(items) for _, items in stages), sum(w.numel() for _, items in stages for w, _ in items)
                found = row[shape] = {"matrices": matrices, "mweights": weights / 1e6, "input_sum": inputs[shape]}
                torch.cuda.current_stream(device).synchronize()
                for workers in a.workers if shape == "expert" else [1]:
                    groups = a.groups if shape == "expert" else 1
                    run(stages, bits, keep, device, workers, groups)  # untimed at this concurrency
                    times = []
                    for _ in range(a.repeats):
                        elapsed, results = run(stages, bits, keep, device, workers, groups)
                        times.append(elapsed / groups)
                        for result in results:
                            if len(result) != matrices:
                                sys.exit(f"{code.name} {shape}: incomplete group")
                            digest = checksum([packed[name] for packed, _, _ in result for name in SUFFIXES])
                            if digest != found.setdefault("packed_sum", digest):
                                sys.exit(f"{code.name} {shape}: runs differ: {digest} vs {found['packed_sum']}")
                    seconds = statistics.median(times)
                    found[f"ms_per_matrix_w{workers}"] = seconds / matrices * 1e3
                    found[f"ms_per_mweight_w{workers}"] = seconds / weights * 1e9
                errors = [m["hessian_weighted_relative_error"] for _, m, _ in result]
                found["hessian_relative_error"] = statistics.fmean(errors)
                if a.real_experts:
                    found["matrix_errors"] = dict(zip(names, errors, strict=True))
            rows.append(row)
            print(json.dumps(row), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
