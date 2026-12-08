#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FITQ split-trellis encoder bench (#452 encoder duel). See docs/fitq-encode-bench.md.

Measures, on one CUDA device, for fixed deterministic inputs:

* kernel: ``fitq.encode_tiles(X, code, keep)`` (both tail-biting beam passes of the vendored
  ``fitq_pmsplit.cu`` kernel plus their glue) on one LDLQ block's worth of tiles of each projection shape,
  CUDA events, warmup + N repeats, median and min ms, tiles/s;
* batch: one LDLQ step of every routed expert of a layer in one encoder call (gate + up of all 288 experts, or
  all 288 down projections): ``fitq.encode_tiles_batch(X, code, keep, segments=...)`` when the tree has it, else
  ``encode_tiles`` looped per projection (the base); MUL1's ``quantize_tiles`` looped per projection is the
  reference line;
* e2e: ``gptqmodel.utils.glm5_core.quantize_projection`` (the quantizer entry, which dispatches to
  ``fitq.quantize_fitq``) on a whole projection, seconds per projection, with MUL1 on the same weight and
  Hessian as the reference line.

Every case's output (encoded states, or the packed projection tensors) is hashed with xxh3-128 and compared
with the golden of the base kernel (5583e1768) for this GPU arch; a mismatch is a hard FAIL for that case.
Inputs are generated from integer hashing (splitmix64 + Irwin-Hall, exact in fp64), so they are bit-identical
on every host; their hashes are part of the golden too.

The contract with entrants: keep ``fitq.encode_tiles(X, code, keep)`` and
``glm5_core.quantize_projection(..., codebook="fitq", fitq_keep=keep)`` callable as at 5583e1768; optionally add
``fitq.encode_tiles_batch(X, code, keep, *, segments)`` (reference: GPTQModel work/claude/fitq-enc-bench), whose
output must equal ``torch.cat`` of ``encode_tiles`` over the segments.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import xxhash

SCHEMA = "gptqmodel.fitq-encode-bench/1"
GOLDEN_SCHEMA = "gptqmodel.fitq-encode-golden/1"
BASE_SHA = "5583e1768"

# GLM-5.3-Flash (hidden 4096, moe_intermediate 2048, q_lora_rank 1536, 64 heads x 256): native [out, in].
SHAPES = {
    "exp_gate_up": dict(shape=(2048, 4096), code=4, what="routed expert gate_proj / up_proj"),
    "exp_down": dict(shape=(4096, 2048), code=4, what="routed expert down_proj"),
    "core_q_a": dict(shape=(1536, 4096), code=6, what="self_attn.q_a_proj"),
    "core_q_b": dict(shape=(16384, 1536), code=6, what="self_attn.q_b_proj"),
}
KEEPS = (1024, 2048)
N_ROUTED_EXPERTS = 288  # GLM-5.3-Flash text_config.n_routed_experts (per MoE layer)
SWEEP_EXPERTS = (1, 8, 16, 32, 64, 288)  # experts per encoder call in the --sweep cases (keep 1024)
BATCHES = {  # one LDLQ step (16 input rows) of every routed expert projection of one layer, one encoder call
    "layer_gate_up": dict(proj=(2048, 4096), n_proj=2 * N_ROUTED_EXPERTS, code=4,
                          what="gate_proj + up_proj of all 288 routed experts"),
    "layer_down": dict(proj=(4096, 2048), n_proj=N_ROUTED_EXPERTS, code=4,
                       what="down_proj of all 288 routed experts"),
}
REAL = {  # fixture key prefix -> (weight key, hessian key)
    "real_e241_gate": ("gate_proj.weight", "gate_up"),
    "real_e241_down": ("down_proj.weight", "down"),
}


# --------------------------------------------------------------------------------------------- inputs
def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def det_normal(count: int, stream: int) -> np.ndarray:
    """Approximately N(0, 1) fp32, bit-identical on every platform: Irwin-Hall sum of 12 24-bit uniforms
    (every partial sum is exact in fp64), minus 6."""
    out = np.empty(count, dtype=np.float32)
    step = 1 << 22
    for i in range(0, count, step):
        m = min(step, count - i)
        idx = np.arange((i * 12), (i + m) * 12, dtype=np.uint64) + np.uint64(stream) * np.uint64(1 << 40)
        u = (_splitmix64(idx) >> np.uint64(40)).astype(np.float64) * (2.0 ** -24)
        out[i:i + m] = (u.reshape(m, 12).sum(axis=1) - 6.0).astype(np.float32)
    return out


def tiles_input(B: int, stream: int) -> torch.Tensor:
    """[B, 64, 4] fp32 encoder targets in units of the row scale (rotated LDLQ weights are ~Gaussian)."""
    return torch.from_numpy(det_normal(B * 256, stream).reshape(B, 64, 4).copy())


def synthetic_projection(shape, stream: int):
    """Native bf16 weight [out, in] and a raw fp32 Hessian [in, in]: lognormal channel energies plus a decaying
    rank-16 shared component (built with elementwise fp64 ops only, so it is platform-exact)."""
    out_f, in_f = shape
    w = torch.from_numpy(det_normal(out_f * in_f, stream).reshape(out_f, in_f)).mul_(0.02).to(torch.bfloat16)
    d = np.exp(0.5 * det_normal(in_f, stream + 1).astype(np.float64))
    H = np.diag(d)
    for r in range(16):
        u = det_normal(in_f, stream + 2 + r).astype(np.float64)
        H += np.multiply.outer(u, u) * (2.0 * 0.8 ** r / in_f)
    H *= 4096.0
    return w, torch.from_numpy(H.astype(np.float32)), 4096


def xxh(*tensors: torch.Tensor) -> str:
    h = xxhash.xxh3_128()
    for t in tensors:
        t = t.detach().contiguous().cpu().reshape(-1)
        h.update(str(t.dtype).encode() + str(t.numel()).encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- imports
def import_fitq(src: Path):
    """Import the entrant tree's fitq / glm5_core without gptqmodel/__init__ (same stub trick as the #443
    pilot's fork_module): only the quantizer modules and the ExLlamaV3 JIT extension load."""
    root = src / "gptqmodel"
    for package, path in (("gptqmodel", root), ("gptqmodel.utils", root / "utils")):
        if package not in sys.modules:
            module = types.ModuleType(package)
            module.__path__ = [str(path)]
            module.__spec__ = importlib.util.spec_from_loader(package, loader=None, is_package=True)
            sys.modules[package] = module
    F = importlib.import_module("gptqmodel.exllamav3.modules.quant.exl3_lib.fitq")
    core = importlib.import_module("gptqmodel.utils.glm5_core")
    return F, core


# --------------------------------------------------------------------------------------------- timing
def time_cuda(fn, warmup: int, reps: int):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ms, last = [], None
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        last = fn()
        b.record()
        b.synchronize()
        ms.append(a.elapsed_time(b))
    return ms, last


def time_wall(fn, reps: int):
    secs, outs = [], []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        o = fn()
        torch.cuda.synchronize()
        secs.append(time.perf_counter() - t)
        outs.append(o)
    return secs, outs


def stats(xs):
    return dict(median=statistics.median(xs), min=min(xs), max=max(xs), n=len(xs), all=[round(x, 6) for x in xs])


# --------------------------------------------------------------------------------------------- env
def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


def environment(dev, src: Path, sha: str):
    p = torch.cuda.get_device_properties(dev)
    cc = torch.cuda.get_device_capability(dev)
    return dict(
        host=socket.gethostname(), machine=platform.machine(), python=sys.version.split()[0],
        torch=torch.__version__, torch_cuda=torch.version.cuda, gpu=p.name, cc=f"{cc[0]}.{cc[1]}",
        arch=f"sm{cc[0]}{cc[1]}", sm_count=p.multi_processor_count, gpu_mem_gib=round(p.total_memory / 2 ** 30, 1),
        driver=_run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
        nvcc=(_run(["nvcc", "--version"]).splitlines() or [""])[-1],
        sha=sha, src=str(src), build_root=os.environ.get("GPTQMODEL_EXLLAMAV3_BUILD_ROOT"),
        torch_cuda_arch_list=os.environ.get("TORCH_CUDA_ARCH_LIST"),
    )


def psi():
    out = {}
    for k in ("cpu", "memory"):
        try:
            out[k] = Path(f"/proc/pressure/{k}").read_text().splitlines()[0]
        except OSError:
            out[k] = None
    return out


def gpu_sample():
    return _run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu",
                 "--format=csv,noheader"]) + f"  psi cpu: {psi()['cpu']}"


# --------------------------------------------------------------------------------------------- cases
def kernel_cases(selected):
    for name, spec in SHAPES.items():
        for code in (4, 6):
            for keep in KEEPS:
                cid = f"kernel/{name}/t{code}/k{keep}"
                if selected(cid):
                    yield cid, name, spec, code, keep


def e2e_cases(selected, fixture):
    for name, spec in SHAPES.items():
        for keep in KEEPS:
            cid = f"e2e/{name}/t{spec['code']}/k{keep}"
            if selected(cid):
                yield cid, name, spec["shape"], spec["code"], keep, None
    if fixture is not None:
        for name in REAL:
            for keep in KEEPS:
                cid = f"e2e/{name}/t4/k{keep}"
                if selected(cid):
                    yield cid, name, None, 4, keep, fixture


def stream_of(name: str) -> int:
    return 1 + 1000 * (list(SHAPES).index(name) + 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src", type=Path, default=Path.cwd(), help="tree holding gptqmodel/ (default: cwd)")
    ap.add_argument("--sha", default="unknown", help="commit of --src, recorded in the results")
    ap.add_argument("--label", default=None, help="run label (default: sha)")
    ap.add_argument("--tool", default=None, help="commit of the bench itself, recorded in the results")
    ap.add_argument("--golden", type=Path, default=Path(__file__).resolve().parent.parent
                    / "scripts/fitq_encode_bench/golden.json")
    ap.add_argument("--write-golden", action="store_true",
                    help="record this run's hashes as the golden for this GPU arch (base kernel only)")
    ap.add_argument("--baseline", type=Path, default=None, help="results.json of the base on this host (speedups)")
    ap.add_argument("--fixture", type=Path, default=None, help="real-expert safetensors (docs/fitq-encode-bench.md)")
    ap.add_argument("--cases", default="", help="comma-separated substrings; a case runs if any matches")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--skip-kernel", action="store_true")
    ap.add_argument("--skip-batch", action="store_true")
    ap.add_argument("--batch-reps", type=int, default=3)
    ap.add_argument("--sweep", action="store_true",
                    help="experts-per-call sweep of the batch cases at keep 1024 (adds ~10 min on GB10)")
    ap.add_argument("--sweep-reps", type=int, default=1)
    ap.add_argument("--kernel-warmup", type=int, default=2)
    ap.add_argument("--kernel-reps", type=int, default=10)
    ap.add_argument("--e2e-reps", type=int, default=3)
    ap.add_argument("--mul1-reps", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="kernel reps 3, e2e / MUL1 reps 1")
    ap.add_argument("--build-only", action="store_true", help="JIT-build / load the extension of --src and exit")
    a = ap.parse_args()
    if a.build_only:
        import_fitq(a.src.resolve())
        ext = importlib.import_module("gptqmodel.exllamav3.ext")
        t = time.perf_counter()
        ok = ext.prewarm_exllamav3_extension()
        print(f"[bench] extension {'ready' if ok else 'FAILED: ' + str(ext.exllamav3_runtime_error())} "
              f"in {time.perf_counter() - t:.0f}s (build root {os.environ.get('GPTQMODEL_EXLLAMAV3_BUILD_ROOT')})")
        sys.exit(0 if ok else 1)
    if a.quick:
        a.kernel_reps, a.e2e_reps, a.mul1_reps, a.kernel_warmup, a.batch_reps = 3, 1, 1, 1, 1
    pats = [p for p in a.cases.split(",") if p]
    selected = (lambda cid: any(p in cid for p in pats)) if pats else (lambda cid: True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    src = a.src.resolve()
    F, core = import_fitq(src)
    env = environment(dev, src, a.sha)
    arch = env["arch"]
    golden_all = json.loads(a.golden.read_text()) if a.golden.exists() else {"schema": GOLDEN_SCHEMA, "arch": {}}
    golden = golden_all.get("arch", {}).get(arch, {}).get("cases", {})
    other_arch = {k: v.get("cases", {}) for k, v in golden_all.get("arch", {}).items() if k != arch}
    base = {}
    if a.baseline and a.baseline.exists():
        base = {c["id"]: c for c in json.loads(a.baseline.read_text())["cases"]}
    fixture = None
    if a.fixture is not None:
        from safetensors import safe_open
        with safe_open(str(a.fixture), framework="pt") as f:
            fixture = dict(tensors={k: f.get_tensor(k) for k in f.keys()}, meta=f.metadata())
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"[bench] {env['host']} {env['gpu']} {arch} sms={env['sm_count']} torch={env['torch']} sha={a.sha}",
          flush=True)

    cases = []

    def verdict(cid, in_h, out_h):
        g = golden.get(cid)
        x = {k: (v.get(cid, {}).get("output") == out_h) for k, v in other_arch.items() if cid in v}
        if g is None:
            return dict(exact="no-golden", golden=None, cross_arch_equal=x)
        if g.get("input") != in_h:
            return dict(exact="FAIL-input", golden=g, cross_arch_equal=x)
        return dict(exact="yes" if g.get("output") == out_h else "FAIL", golden=g, cross_arch_equal=x)

    # Warm the extension (JIT load), CUDA context, cuBLAS and both codebook paths before timing anything.
    t0 = time.perf_counter()
    Xw = tiles_input(8, 7).to(dev)
    F.encode_tiles(Xw, F.CODES[4], 64)
    ww, Hw, cw = synthetic_projection((256, 256), 5)
    for cb in ("fitq", "mul1"):
        core.quantize_projection(ww.to(dev), {"H": Hw.to(dev), "count": cw, "finalized": False}, bits=4, seed=787,
                                 sigma=.025, device=str(dev), codebook=cb)
    torch.cuda.synchronize()
    print(f"[bench] warm {time.perf_counter() - t0:.1f}s  gpu: {gpu_sample()}", flush=True)
    samples = [dict(at="start", gpu=gpu_sample())]

    if not a.skip_kernel:
        for cid, name, spec, code, keep in kernel_cases(selected):
            out_f, in_f = spec["shape"]
            B = out_f // 16
            X = tiles_input(B, stream_of(name)).to(dev)
            c = F.CODES[code]
            ms, st = time_cuda(lambda: F.encode_tiles(X, c, keep), a.kernel_warmup, a.kernel_reps)
            ok_tb = bool(F.check_tailbiting(st))
            in_h, out_h = xxh(X), xxh(st)
            s = stats(ms)
            row = dict(id=cid, kind="kernel", shape_name=name, shape=[out_f, in_f], code=f"t{code}", keep=keep,
                       tiles=B, calls_per_projection=in_f // 16, kernel_ms=s,
                       tiles_per_s=B / (s["median"] / 1e3), tiles_per_s_best=B / (s["min"] / 1e3),
                       tailbiting=ok_tb, input_xxh=in_h, output_xxh=out_h, **verdict(cid, in_h, out_h))
            if not ok_tb:
                row["exact"] = "FAIL-tailbiting"
            b = base.get(cid)
            if b:
                row["speedup_vs_base"] = b["kernel_ms"]["median"] / s["median"]
            cases.append(row)
            print(f"[kernel] {cid:30s} B={B:5d} median {s['median']:8.2f} ms  min {s['min']:8.2f} ms  "
                  f"{row['tiles_per_s']:9.0f} tiles/s  exact={row['exact']}", flush=True)
            del X, st
        samples.append(dict(at="after-kernel", gpu=gpu_sample()))

    def sweep(name, spec, X, X2, segs, per, in_h, c, Q, batch_api, selected):
        """Experts per encoder call: the same layer step split into chunks of E experts. Every variant's
        concatenated output must equal the 288-expert golden (tiles are independent), so no new goldens."""
        code, keep = spec["code"], 1024
        ppe = spec["n_proj"] // N_ROUTED_EXPERTS          # projections per expert (2 for gate + up)
        tpe = ppe * per                                    # tiles per expert
        B = X.shape[0]
        gid = f"batch/{name}/t{code}/k{keep}"
        variants = [("fitq_loop", "base: encode_tiles per projection"),
                    ("fitq_onecall", "encode_tiles once per chunk (base kernel, one launch pair)")]
        if batch_api is not None:
            variants.append(("fitq_batch_api", "encode_tiles_batch once per chunk"))
        variants.append(("mul1_onecall", "MUL1 quantize_tiles once per chunk"))
        for e in SWEEP_EXPERTS:
            cid = f"sweep/{name}/t{code}/k{keep}/e{e}"
            if not selected(cid):
                continue
            chunks = [(o, min(o + e * tpe, B)) for o in range(0, B, e * tpe)]
            for var, what in variants:
                def run_chunk(lo, hi):
                    if var == "fitq_loop":
                        return torch.cat([F.encode_tiles(X[o:o + per], c, keep) for o in range(lo, hi, per)])
                    if var == "fitq_onecall":
                        return F.encode_tiles(X[lo:hi], c, keep)
                    if var == "fitq_batch_api":
                        return batch_api(X[lo:hi], c, keep, segments=[per] * ((hi - lo) // per))
                    return Q.quantize_tiles(X2[lo:hi], {"K": code, "codebook": "mul1"})[1]

                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                base_alloc = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                ms, out = time_cuda(lambda: torch.cat([run_chunk(lo, hi) for lo, hi in chunks]), 0, a.sweep_reps)
                peak = torch.cuda.max_memory_allocated()
                out_h = xxh(out)
                del out
                s_ = stats([x / 1e3 for x in ms])
                if var.startswith("fitq"):
                    v = verdict(gid, in_h, out_h)
                    exact = v["exact"]
                else:
                    mrow = next((r for r in cases if r["id"] == gid), None)
                    exact = "info:" + ("unchecked" if mrow is None else
                                       "same-as-looped" if mrow["mul1_xxh"] == out_h else "differs-from-looped")
                row = dict(id=f"{cid}/{var}", kind="sweep", shape_name=name, code=f"t{code}", keep=keep,
                           experts_per_call=e, chunks=len(chunks), tiles_per_call=e * tpe, tiles=B, variant=var,
                           what=what, layer_step_s=s_, tiles_per_s=B / s_["median"],
                           peak_gib=peak / 2 ** 30, peak_extra_gib=(peak - base_alloc) / 2 ** 30,
                           golden_case=gid, input_xxh=in_h, output_xxh=out_h, exact=exact)
                cases.append(row)
                print(f"[sweep]  {cid:34s} {var:15s} chunks={len(chunks):3d}  {s_['median']:7.2f} s/step  "
                      f"{row['tiles_per_s']:8.0f} tiles/s  peak +{row['peak_extra_gib']:6.2f} GiB  exact={exact}",
                      flush=True)

    if not a.skip_batch:
        Q = importlib.import_module("gptqmodel.exllamav3.modules.quant.exl3_lib.quantize")
        batch_api = getattr(F, "encode_tiles_batch", None)
        api = "encode_tiles_batch" if batch_api is not None else "loop:encode_tiles"
        for bi, (name, spec) in enumerate(BATCHES.items()):
            code = spec["code"]
            ids = [f"batch/{name}/t{code}/k{keep}" for keep in KEEPS]
            sweep_ids = [f"sweep/{name}/t{code}/k1024/e{e}" for e in SWEEP_EXPERTS] if a.sweep else []
            if not any(selected(cid) for cid in ids + sweep_ids):
                continue
            out_f, in_f = spec["proj"]
            per = out_f // 16
            segs = [per] * spec["n_proj"]
            B = sum(segs)
            X = tiles_input(B, 90001 + 1000 * bi).to(dev)
            in_h = xxh(X)
            c = F.CODES[code]
            X2 = X.reshape(B, 256)
            qa = {"K": code, "codebook": "mul1"}

            def mul1_loop():
                return torch.cat([Q.quantize_tiles(X2[o:o + per], qa)[1] for o in range(0, B, per)])

            mms, midx = time_cuda(mul1_loop, 0, a.mul1_reps)
            m_s = stats([x / 1e3 for x in mms])
            m_h = xxh(midx)
            del midx
            for keep, cid in zip(KEEPS, ids):
                if not selected(cid):
                    continue
                if batch_api is not None:
                    fn = lambda: batch_api(X, c, keep, segments=segs)  # noqa: E731
                else:
                    fn = lambda: torch.cat([F.encode_tiles(X[o:o + per], c, keep)  # noqa: E731
                                            for o in range(0, B, per)])
                ms, st = time_cuda(fn, 0, a.batch_reps)
                ok_tb = bool(F.check_tailbiting(st))
                out_h = xxh(st)
                del st
                s_ = stats([x / 1e3 for x in ms])
                row = dict(id=cid, kind="batch", shape_name=name, what=spec["what"], shape=[out_f, in_f],
                           projections=spec["n_proj"], code=f"t{code}", keep=keep, tiles=B, api=api,
                           batch_s=s_, tiles_per_s=B / s_["median"], tiles_per_s_best=B / s_["min"],
                           ldlq_steps_per_layer=in_f // 16, layer_est_s=s_["median"] * (in_f // 16),
                           mul1_batch_s=m_s, mul1_api="loop:quantize_tiles", mul1_xxh=m_h,
                           fitq_over_mul1=s_["median"] / m_s["median"], tailbiting=ok_tb,
                           input_xxh=in_h, output_xxh=out_h, **verdict(cid, in_h, out_h))
                if not ok_tb:
                    row["exact"] = "FAIL-tailbiting"
                b = base.get(cid)
                if b:
                    row["speedup_vs_base"] = b["batch_s"]["median"] / s_["median"]
                cases.append(row)
                print(f"[batch]  {cid:30s} {spec['n_proj']}x{per} = {B} tiles  median {s_['median']:7.2f} s  "
                      f"min {s_['min']:7.2f} s  {row['tiles_per_s']:8.0f} tiles/s  MUL1 {m_s['median']:6.2f} s  "
                      f"layer est {row['layer_est_s']:7.0f} s  {api}  exact={row['exact']}", flush=True)
            if any(selected(cid) for cid in sweep_ids):
                sweep(name, spec, X, X2, segs, per, in_h, c, Q, batch_api, selected)
            del X, X2
            torch.cuda.empty_cache()
        samples.append(dict(at="after-batch", gpu=gpu_sample()))

    if not a.skip_e2e:
        mul1 = {}
        for cid, name, shape, code, keep, fx in e2e_cases(selected, fixture):
            if fx is None:
                w, H, count = synthetic_projection(shape, stream_of(name) + 500)
                ident = 0
            else:
                wk, hk = REAL[name]
                w, H = fx["tensors"][wk], fx["tensors"][hk + ".H"]
                count = int(fx["meta"][hk + ".count"])
                ident = int(fx["meta"].get(hk + ".identity_rows", "0"))
                shape = tuple(w.shape)
            in_h = xxh(w, H) + f":{count}:{ident}"
            wd, Hd = w.to(dev), H.to(dev)

            def run(cb, **kw):
                raw = {"H": Hd, "count": count, "finalized": False}
                if ident:
                    raw["identity_rows"] = ident
                packed, metrics, _ = core.quantize_projection(wd, raw, bits=code, seed=787, sigma=.025,
                                                              device=str(dev), codebook=cb, **kw)
                return xxh(*(packed[k] for k in sorted(packed))), metrics["hessian_weighted_relative_error"]

            secs, outs = time_wall(lambda: run("fitq", fitq_keep=keep), a.e2e_reps)
            hashes = sorted({o[0] for o in outs})
            out_h = outs[0][0]
            if name not in mul1:
                ms_, mo = time_wall(lambda: run("mul1"), a.mul1_reps)
                mul1[name] = dict(s=stats(ms_), xxh=mo[0][0], rel_err=mo[0][1],
                                  deterministic=len({o[0] for o in mo}) == 1)
            s = stats(secs)
            out_f, in_f = shape
            tiles = (out_f // 16) * (in_f // 16)
            row = dict(id=cid, kind="e2e", shape_name=name, shape=[out_f, in_f], code=f"t{code}", keep=keep,
                       tiles=tiles, e2e_s=s, tiles_per_s=tiles / s["median"],
                       hessian_rel_err=outs[0][1], deterministic=len(hashes) == 1,
                       mul1_s=mul1[name]["s"], mul1_rel_err=mul1[name]["rel_err"], mul1_xxh=mul1[name]["xxh"],
                       fitq_over_mul1=s["median"] / mul1[name]["s"]["median"],
                       input_xxh=in_h, output_xxh=out_h, **verdict(cid, in_h, out_h))
            if len(hashes) != 1:
                row["exact"] = "FAIL-nondeterministic"
                row["output_xxh_all"] = hashes
            kc = next((c for c in cases if c["kind"] == "kernel" and c["shape_name"] == name
                       and c["code"] == f"t{code}" and c["keep"] == keep), None)
            if kc:
                row["kernel_share_est"] = kc["calls_per_projection"] * kc["kernel_ms"]["median"] / 1e3 / s["median"]
            b = base.get(cid)
            if b:
                row["speedup_vs_base"] = b["e2e_s"]["median"] / s["median"]
            cases.append(row)
            print(f"[e2e]    {cid:30s} {out_f}x{in_f} median {s['median']:7.2f} s  min {s['min']:7.2f} s  "
                  f"MUL1 {mul1[name]['s']['median']:6.2f} s  ({row['fitq_over_mul1']:.1f}x)  exact={row['exact']}",
                  flush=True)
            del wd, Hd
            torch.cuda.empty_cache()
        samples.append(dict(at="end", gpu=gpu_sample()))

    fails = [c["id"] for c in cases if c["exact"] != "yes" and not c["exact"].startswith("info:")]
    hard = [c["id"] for c in cases if c["exact"].startswith("FAIL")]
    result = dict(schema=SCHEMA, label=a.label or a.sha, tool=a.tool, env=env, base_sha=BASE_SHA,
                  golden=str(a.golden), baseline=str(a.baseline) if a.baseline else None,
                  settings=dict(kernel_warmup=a.kernel_warmup, kernel_reps=a.kernel_reps, e2e_reps=a.e2e_reps,
                                mul1_reps=a.mul1_reps, batch_reps=a.batch_reps, sweep=a.sweep,
                                sweep_reps=a.sweep_reps, cases=a.cases, fixture=str(a.fixture) if a.fixture else None),
                  gpu_samples=samples, cases=cases, exact_all=not fails, hard_fail=hard,
                  not_exact_or_unchecked=fails)
    (a.out / "results.json").write_text(json.dumps(result, indent=1))
    (a.out / "results.md").write_text(markdown(result))
    print(markdown(result))

    if a.write_golden:
        entry = golden_all.setdefault("arch", {}).setdefault(arch, {})
        entry.update(sha=a.sha, host=env["host"], gpu=env["gpu"], torch=env["torch"], hash="xxh3_128")
        gc = entry.setdefault("cases", {})
        for c in cases:
            if c["kind"] != "sweep":  # sweep rows are checked against the 288-expert batch golden
                gc[c["id"]] = dict(input=c["input_xxh"], output=c["output_xxh"])
        golden_all["schema"] = GOLDEN_SCHEMA
        golden_all["base_sha"] = BASE_SHA
        a.golden.write_text(json.dumps(golden_all, indent=1, sort_keys=True) + "\n")
        print(f"[bench] wrote golden for {arch}: {len(gc)} cases -> {a.golden}")
    if hard:
        print(f"[bench] EXACTNESS FAIL: {hard}")
        sys.exit(3)


def markdown(r) -> str:
    e = r["env"]
    L = [f"# FITQ encoder bench: {r['label']}", "",
         f"`{e['sha']}` on {e['host']} ({e['gpu']}, {e['arch']}, {e['sm_count']} SMs, driver {e['driver']}, "
         f"torch {e['torch']}). Golden: base `{r['base_sha']}`. "
         f"Exact on all checked cases: **{'yes' if r['exact_all'] else 'no'}**"
         + (f"; hard FAIL: {', '.join(r['hard_fail'])}" if r["hard_fail"] else "") + ".", "",
         "Kernel = `encode_tiles` on one LDLQ block (tiles = out/16), both beam passes; "
         "e2e = `quantize_projection` of the whole projection; speedup = base median / this median.", "",
         "| case | tiles | kernel ms (med / min) | tiles/s | e2e s (med / min) | e2e tiles/s | MUL1 s | FITQ/MUL1 "
         "| kernel share | speedup vs base | exact |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]

    def f(x, p=2):
        return "-" if x is None else f"{x:.{p}f}"

    for c in r["cases"]:
        sp = f(c.get("speedup_vs_base"), 3) + ("x" if c.get("speedup_vs_base") else "")
        if c["kind"] in ("batch", "sweep"):
            continue
        if c["kind"] == "kernel":
            L.append(f"| {c['id']} | {c['tiles']} | {f(c['kernel_ms']['median'])} / {f(c['kernel_ms']['min'])} "
                     f"| {c['tiles_per_s']:.0f} | - | - | - | - | - | {sp} | {c['exact']} |")
        else:
            L.append(f"| {c['id']} | {c['tiles']} | - | - | {f(c['e2e_s']['median'])} / {f(c['e2e_s']['min'])} "
                     f"| {c['tiles_per_s']:.0f} | {f(c['mul1_s']['median'])} | {f(c['fitq_over_mul1'], 1)}x "
                     f"| {f(c.get('kernel_share_est'))} | {sp} | {c['exact']} |")
    bt = [c for c in r["cases"] if c["kind"] == "batch"]
    if bt:
        L += ["", "Batch = one LDLQ step (16 input rows) of every routed expert projection of one layer in one encoder "
              "call (`encode_tiles_batch`, or `encode_tiles` looped per projection when the tree lacks it); layer est = "
              "batch s x LDLQ steps per projection; MUL1 = `quantize_tiles` looped per projection on the same tiles.", "",
              "| case | projections x tiles | encoder | batch s (med / min) | tiles/s | layer est s | MUL1 batch s "
              "| FITQ/MUL1 | speedup vs base | exact |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for c in bt:
            sp = f(c.get("speedup_vs_base"), 3) + ("x" if c.get("speedup_vs_base") else "")
            L.append(f"| {c['id']} | {c['projections']} x {c['tiles'] // c['projections']} | {c['api']} "
                     f"| {f(c['batch_s']['median'])} / {f(c['batch_s']['min'])} | {c['tiles_per_s']:.0f} "
                     f"| {c['layer_est_s']:.0f} | {f(c['mul1_batch_s']['median'])} | {f(c['fitq_over_mul1'], 1)}x "
                     f"| {sp} | {c['exact']} |")
    sw = [c for c in r["cases"] if c["kind"] == "sweep"]
    if sw:
        L += ["", "Sweep = the keep-1024 batch step split into calls of E experts (gate_up: 256 tiles per expert, "
              "down: 256); s per layer-step = all chunks; peak = extra allocator peak over the inputs. Every FITQ "
              "variant must reproduce the 288-expert golden.", "",
              "| batch | experts/call | chunks | variant | s per layer-step | tiles/s | peak extra GiB | exact |",
              "|---|---:|---:|---|---:|---:|---:|---|"]
        for c in sw:
            L.append(f"| {c['shape_name']} | {c['experts_per_call']} | {c['chunks']} | {c['variant']} "
                     f"| {f(c['layer_step_s']['median'])} | {c['tiles_per_s']:.0f} | {f(c['peak_extra_gib'])} "
                     f"| {c['exact']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
