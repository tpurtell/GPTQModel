# SPDX-License-Identifier: Apache-2.0
"""Profile and bit-compare the k128 Hessian accumulator paths on one CUDA device.

python tests/benchmark_exl3_hessian_accumulator.py [--quick] [--sections order,digest,sweep,profile]

Set TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 and NVIDIA_TF32_OVERRIDE=0: some containers enable TF32.

Prints one JSON object per line. Shapes are GLM-5.3-Flash's: dense KDA layers
(4096 attention/MLP inputs, 8192 o_proj, 12288 down_proj; BF16 rows), the routed
MLA layer (1536 q_b, 16384 o_proj) and the routed experts (4096 gate/up and
2048 down inputs; FP32 2048-row chunks, about 51k rows per expert).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location(
    "exl3_hessian_bench", Path(__file__).parents[1] / "gptqmodel/utils/exl3_hessian.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
Accumulator = module.BoundedHessianAccumulator

CORPUS_ROWS = 1_842_467
EXPERT_ROWS = CORPUS_ROWS * 8 // 288


def emit(**fields):
    print(json.dumps(fields), flush=True)


def digest(matrix):
    return hashlib.sha256(matrix.contiguous().cpu().view(torch.int32).numpy().tobytes()).hexdigest()[:16]


def rows_for(count, width, dtype, seed, spread=4):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    value = torch.randn((count, width), generator=generator, device="cuda")
    if spread:
        value *= torch.exp2(torch.randint(-spread, spread + 1, (count, width), generator=generator,
                                          device="cuda").float())
    return value.to(dtype)


def timed(fn, repeat=3):
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


def section_order(quick):
    """Is every cuBLAS product a sequential FMA chain (== fused single product), and symmetric?"""
    widths = [64, 512, 1536, 2048, 4096] if quick else [64, 100, 512, 1536, 2048, 4096, 8192]
    for width in widths:
        ks = range(1, 129) if width <= 2048 else [1, 2, 3, 7, 16, 31, 64, 77, 100, 127, 128]
        for dtype in (torch.bfloat16, torch.float32):
            mismatched, asymmetric = [], []
            for k in ks:
                rows = rows_for(k, width, dtype, seed=width * 1000 + k, spread=6)
                value = rows.float()
                product = torch.mm(value.T, value)
                if not torch.equal(product.view(torch.int32), product.T.contiguous().view(torch.int32)):
                    asymmetric.append(k)
                total = torch.zeros((width, width), dtype=torch.float64, device="cuda")
                status = torch.zeros((), dtype=torch.int32, device="cuda")
                module._launch_fused(rows, total, status, 128)
                fused = module._mirror_upper(total).float()
                if not torch.equal(fused.view(torch.int32), product.view(torch.int32)):
                    mismatched.append(k)
            emit(section="order", width=width, dtype=str(dtype), ks=len(list(ks)),
                 mismatched=mismatched[:20], mismatched_count=len(mismatched),
                 asymmetric=asymmetric[:20], asymmetric_count=len(asymmetric))


def accumulate(kernel, width, chunks, max_rows=128, fail_stop=True):
    acc = Accumulator(width, device="cuda", max_rows=max_rows, fail_stop=fail_stop, kernel=kernel)
    for chunk in chunks:
        acc.add(chunk)
    return acc


def section_digest(quick):
    cases = [
        ("dense-bf16", 4096, torch.bfloat16, [4096, 4096, 1000, 1]),
        ("dense-bf16-o", 8192, torch.bfloat16, [2048, 77]),
        ("qb-bf16", 1536, torch.bfloat16, [3000, 129, 128, 127]),
        ("expert-in-fp32", 4096, torch.float32, [2048] * 6 + [37]),
        ("expert-down-fp32", 2048, torch.float32, [2048] * 8 + [1, 2048, 255]),
        ("odd-width", 1000, torch.float32, [300, 5]),
        ("narrow", 17, torch.float16, [1, 2, 3, 500]),
        ("kv-b", 512, torch.bfloat16, [2048, 6, 133, 1]),
        ("expert-down-tails", 2048, torch.float32, [2048, 5, 6, 7, 2048 + 6, 1]),
    ]
    if not quick:
        cases.append(("dense-bf16-down", 12288, torch.bfloat16, [2048, 300]))
    for name, width, dtype, counts in cases:
        chunks = [rows_for(n, width, dtype, seed=i + 17 * width) for i, n in enumerate(counts)]
        out, kernels = {}, {}
        for kernel in ("torch", "auto"):
            acc = accumulate(kernel, width, chunks)
            out[kernel] = digest(acc.snapshot())
            kernels[kernel] = acc.kernel
            assert acc.count == sum(counts)
        strided = Accumulator(width, device="cuda", fail_stop=True)
        for chunk in chunks:
            strided.add(torch.stack((chunk, chunk), dim=-1)[..., 0])
        out["auto-strided"] = digest(strided.snapshot())
        hosted = Accumulator(width, device="cuda", fail_stop=True)
        for chunk in chunks:
            hosted.add(chunk.cpu())
        out["auto-host-rows"] = digest(hosted.snapshot())
        partial = Accumulator(width, device="cuda", fail_stop=True, max_rows=100)
        reference = Accumulator(width, device="cuda", kernel="torch", fail_stop=True, max_rows=100)
        for chunk in chunks:
            partial.add(chunk)
            reference.add(chunk)
        trusted = module._SELF_CHECK.get((torch.device("cuda", 0), width, 128), frozenset())
        emit(section="digest", case=name, width=width, dtype=str(dtype), rows=counts, digests=out,
             kernels=kernels, untrusted_rows=sorted(set(range(1, 129)) - set(trusted))[:40],
             identical=len(set(out.values())) == 1,
             identical_max_rows_100=digest(partial.snapshot()) == digest(reference.snapshot()))
    empty_fused = Accumulator(64, device="cuda").snapshot()
    empty_torch = Accumulator(64, device="cuda", kernel="torch").snapshot()
    emit(section="digest", case="zero-row", identical=digest(empty_fused) == digest(empty_torch))


def section_profile(shapes):
    for name, width, dtype, chunk_rows, hessians_per_layer, total_rows in shapes:
        chunk = rows_for(chunk_rows, width, dtype, seed=width)
        adds = max(1, min(8, (1 << 30) // (chunk_rows * width * 64)))
        result = dict(section="profile", case=name, width=width, dtype=str(dtype), chunk_rows=chunk_rows,
                      adds=adds)
        for kernel in ("torch", "fused"):
            acc = Accumulator(width, device="cuda", kernel=kernel, fail_stop=True)
            result[f"{kernel}_s_per_add"] = timed(lambda: [acc.add(chunk) for _ in range(adds)]) / adds
        # Breakdown of the cuBLAS path for one add.
        total = torch.zeros((width, width), dtype=torch.float64, device="cuda")
        blocks = [chunk[s:s + 128].float() for s in range(0, chunk_rows, 128)]
        product = torch.empty((width, width), dtype=torch.float32, device="cuda")
        result["torch_mm_s"] = timed(lambda: [torch.mm(b.T, b, out=product) for b in blocks])
        result["torch_add_s"] = timed(lambda: [total.add_(product) for _ in blocks])
        result["torch_isfinite_s"] = timed(lambda: [torch.isfinite(product).all() for _ in blocks])
        result["torch_cast_s"] = timed(lambda: [chunk[s:s + 128].float() for s in range(0, chunk_rows, 128)])
        per_row = {k: result[f"{k}_s_per_add"] / chunk_rows for k in ("torch", "fused")}
        result["speedup"] = per_row["torch"] / per_row["fused"]
        result["layer_s"] = {k: v * total_rows * hessians_per_layer for k, v in per_row.items()}
        emit(**result)
        del total, product, blocks, chunk
        torch.cuda.empty_cache()


def section_sweep():
    configs = []
    for block in (32, 64):
        for block_k in (16, 32):
            for warps in (4, 8):
                for stages in (1, 2, 3):
                    configs.append(dict(block=block, block_k=block_k, num_warps=warps, num_stages=stages))
    for width, dtype, count in ((4096, torch.bfloat16, 4096), (4096, torch.float32, 2048),
                                (12288, torch.bfloat16, 1024), (2048, torch.float32, 2048)):
        rows = rows_for(count, width, dtype, seed=width)
        reference = None
        for config in configs:
            total = torch.zeros((width, width), dtype=torch.float64, device="cuda")
            status = torch.zeros((), dtype=torch.int32, device="cuda")
            try:
                seconds = timed(lambda: module._launch_fused(rows, total.zero_(), status, 128, **config))
            except Exception as error:  # report and continue: some configs exceed resources
                emit(section="sweep", width=width, config=config, error=str(error)[:200])
                continue
            bits = digest(module._mirror_upper(total))
            reference = reference or bits
            fma = count * width * width / 2
            emit(section="sweep", width=width, dtype=str(dtype), rows=count, config=config,
                 ms=seconds * 1e3, tflops=2 * fma / seconds / 1e12, same_bits=bits == reference)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--sections", default="order,digest,sweep,profile")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    props = torch.cuda.get_device_properties(0)
    emit(section="env", device=props.name, sms=props.multi_processor_count, torch=torch.__version__,
         cuda=torch.version.cuda, triton=module.triton.__version__,
         cublas_emulation=os.environ.get("CUBLAS_EMULATION_STRATEGY"))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for width in (2048, 4096, 12288):
            value = torch.randn(128, width, device="cuda")
            torch.mm(value.T, value)
            torch.mm(value[:77].T, value[:77])
        torch.cuda.synchronize()
    emit(section="cublas-kernels", tf32_override=os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
         nvidia_tf32_override=os.environ.get("NVIDIA_TF32_OVERRIDE"),
         kernels=sorted({e.name[:160] for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
                         and "distribution" not in e.name}))
    sections = args.sections.split(",")
    if "order" in sections:
        section_order(args.quick)
    if "digest" in sections:
        section_digest(args.quick)
    if "sweep" in sections:
        section_sweep()
    if "profile" in sections:
        # name, width, dtype, rows per add, Hessians of this shape per layer, rows per Hessian
        shapes = [
            ("dense-attn-mlp-in", 4096, torch.bfloat16, 4096, 2, CORPUS_ROWS),
            ("dense-o", 8192, torch.bfloat16, 4096, 1, CORPUS_ROWS),
            ("dense-down", 12288, torch.bfloat16, 4096, 1, CORPUS_ROWS),
            ("mla-qb", 1536, torch.bfloat16, 4096, 1, CORPUS_ROWS),
            ("mla-o", 16384, torch.bfloat16, 2048, 1, CORPUS_ROWS),
            ("expert-in", 4096, torch.float32, 2048, 288, EXPERT_ROWS),
            ("expert-down", 2048, torch.float32, 2048, 288, EXPERT_ROWS),
        ]
        section_profile(shapes)


if __name__ == "__main__":
    main()
