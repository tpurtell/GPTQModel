# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""quantize_tiles_batch (one LDLQ step of many projections in one launch) against the per-projection path.

The oracle is the single-GPU ``ldlq`` step itself (``_quantize_rows_batch_reference``: host permutation,
``quantize_tiles``, inverse permutation), compared byte for byte; ``test_exllamav3_quantize_tiles.py`` ties
``quantize_tiles`` to the independent torch arithmetic, and a few tiles here are checked against that torch
oracle directly. Native launches run in a child process so a runtime abort is a test failure.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


# (M projections, width n): Qwen4-35B-A3B experts (gate/up n=512, down n=2048), GLM-5.3-Flash experts
# (gate/up n=2048, down n=4096), one-tile and odd tile tails, and a projection count that leaves a ragged
# last wave on any SM count.
SHAPES = [(1, 16), (3, 48), (37, 32), (5, 512), (3, 2048), (2, 4096), (13, 128)]
CODEBOOKS = ("3inst", "mcg", "mul1")


def _codebook(name):
    from gptqmodel.exllamav3.modules.quant.exl3_lib.codebooks import get_codebook

    return get_codebook(name)


def _rows(count, size_n, seed, *, k=64, outliers=False):
    """Row blocks as ldlq sees them: a 16-row slice of an [M, k, n] stack (strided projections)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    stack = torch.randn((count, k, size_n), generator=g) * 1.5
    if outliers:
        # Rows 16..31 are the step under test (block 1).
        stack[0, 19, 5] = 3.0e4
        if count > 1:
            stack[count - 1, 17, size_n - 1] = -7.5e4   # FP16 cost saturation -> rescaled fallback
    return stack.cuda()


def _run_case(name, K, count, size_n, seed, *, outliers=False, nonfinite=False):
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as q

    codebook = _codebook(name)
    k = 64
    stack = _rows(count, size_n, seed, k=k, outliers=outliers)
    if nonfinite:
        stack[count // 2, 16 + 7, 3] = float("nan")
    blk = 1
    rows = stack[:, 16 * blk:16 * (blk + 1)]                 # [M, 16, n] strided view
    tiles_n = size_n // 16

    # Native: outputs land straight in strided slices of whole-matrix buffers.
    wq = torch.full((count, k, size_n), 7.0, device="cuda")
    enc = torch.full((count, k // 16, tiles_n, 256), 1234, dtype=torch.int16, device="cuda")
    status = torch.zeros(count, dtype=torch.int32, device="cuda")
    q.quantize_rows_batch(rows, wq[:, 16 * blk:16 * (blk + 1)], enc[:, blk], K, codebook, status)

    ref_q = torch.empty((count, 16, size_n), device="cuda")
    ref_i = torch.empty((count, tiles_n, 256), dtype=torch.int16, device="cuda")
    ref_status = torch.zeros(count, dtype=torch.int32, device="cuda")
    q._quantize_rows_batch_reference(rows, ref_q, ref_i, K, codebook, ref_status)
    torch.cuda.synchronize()

    got_q = wq[:, 16 * blk:16 * (blk + 1)]
    same_q = torch.equal(got_q.view(torch.int32), ref_q.view(torch.int32))
    same_i = torch.equal(enc[:, blk], ref_i)
    # Nothing outside the step's slices may be touched.
    untouched = bool((wq[:, :16 * blk] == 7.0).all() and (wq[:, 16 * (blk + 1):] == 7.0).all()
                     and (enc[:, :blk] == 1234).all() and (enc[:, blk + 1:] == 1234).all())
    st = status.cpu().tolist()
    expect_nonfinite = [bool(v & 1) for v in ref_status.cpu().tolist()]
    return dict(codebook=name, K=K, M=count, n=size_n, seed=seed, outliers=outliers, nonfinite=nonfinite,
                bytes_equal=bool(same_q and same_i), untouched=untouched, status=st,
                nonfinite_flags_match=[bool(v & 1) for v in st] == expect_nonfinite,
                saturated=[bool(v & 2) for v in st], fallback_failed=[bool(v & 4) for v in st])


def _torch_oracle_case(name, K, seed):
    """Two tiles straight against the independent torch Viterbi oracle of the quantize_tiles test."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_exllamav3_quantize_tiles import _torch_oracle, _uses_native_fp16_cost_acc
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as q

    rows = _rows(1, 32, seed, k=16)
    out = torch.empty_like(rows)
    idx = torch.empty((1, 2, 256), dtype=torch.int16, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    q.quantize_rows_batch(rows, out, idx, K, _codebook(name), status)
    tiles = rows[0].view(2, 4, 2, 2, 2, 8).permute(3, 5, 1, 4, 0, 2).reshape(2, 256)
    # A forced-FP32 build (-DEXL3_VITERBI_FP16_COST=0) declares itself through this variable.
    fp16_acc = _uses_native_fp16_cost_acc() and os.environ.get("EXL3_TEST_COST_MODE") != "fp32"
    values, indices = _torch_oracle(tiles, K, name, fp16_acc=fp16_acc)
    got = out[0].view(2, 4, 2, 2, 2, 8).permute(3, 5, 1, 4, 0, 2).reshape(2, 256).cpu()
    return dict(codebook=name, K=K, oracle_values=bool(torch.equal(got, values)),
                oracle_indices=bool(torch.equal(idx[0].cpu(), indices)))


def _refusal(name, K):
    """None when K fits this device; otherwise whether both paths refuse it with the LDS message."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as q

    props = torch.cuda.get_device_properties(0)
    limit = getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    if 2 * (65536 >> K) * 2 + 704 <= limit or (K == 2 and limit >= 65536):
        return None
    rows = _rows(1, 32, 1, k=16)
    out, idx = torch.empty_like(rows), torch.empty((1, 2, 256), dtype=torch.int16, device="cuda")
    status = torch.zeros(1, dtype=torch.int32, device="cuda")
    messages = []
    for fn in (q.quantize_rows_batch, q._quantize_rows_batch_reference):
        try:
            fn(rows, out, idx, K, _codebook(name), status)
            messages.append(None)
        except RuntimeError as error:
            messages.append(str(error))
    both = all(m is not None and "dynamic shared memory" in m for m in messages)
    return dict(codebook=name, K=K, lds_limit=limit, both_refused=both)


def run_matrix(bits=range(1, 9), shapes=SHAPES, codebooks=CODEBOOKS, oracle=True):
    torch.manual_seed(0)
    cases, failures = [], []
    for name in codebooks:
        for K in bits:
            refused = _refusal(name, K)
            if refused is not None:
                # Neither path fits this K's LDS on this device; both must refuse it identically.
                cases.append(refused)
                if not refused["both_refused"]:
                    failures.append(refused)
                continue
            for i, (count, size_n) in enumerate(shapes):
                case = _run_case(name, K, count, size_n, seed=1000 * K + i)
                cases.append(case)
                if not (case["bytes_equal"] and case["untouched"] and case["nonfinite_flags_match"]
                        and not any(case["fallback_failed"])):
                    failures.append(case)
            for extra in (dict(outliers=True), dict(nonfinite=True)):
                case = _run_case(name, K, 6, 256, seed=77 * K, **extra)
                cases.append(case)
                ok = case["bytes_equal"] and case["untouched"] and case["nonfinite_flags_match"]
                if extra.get("outliers"):
                    ok = ok and case["saturated"][-1] and not any(case["fallback_failed"])
                if extra.get("nonfinite"):
                    ok = ok and case["status"][3] & 1 and sum(bool(v & 1) for v in case["status"]) == 1
                if not ok:
                    failures.append(case)
            if oracle and K in (2, 4):
                o = _torch_oracle_case(name, K, seed=5 + K)
                cases.append(o)
                if not (o["oracle_values"] and o["oracle_indices"]):
                    failures.append(o)
    return cases, failures


def _checks():
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as q

    # Refusals and the empty batch.
    codebook = _codebook("mul1")
    rows = torch.randn(2, 16, 64, device="cuda")
    status = torch.zeros(2, dtype=torch.int32, device="cuda")
    idx = torch.empty(2, 4, 256, dtype=torch.int16, device="cuda")
    q.quantize_rows_batch(rows[:0], rows[:0], idx[:0], 4, codebook, status[:0])
    try:
        q.quantize_rows_batch(rows, rows, idx, 4, codebook, status)
    except RuntimeError as error:
        assert "alias" in str(error), error
    else:
        raise AssertionError("aliased rows were accepted")
    cases, failures = run_matrix()
    print(json.dumps(dict(cases=len(cases), failures=failures)))
    assert not failures, failures


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/HIP required")
def test_quantize_tiles_batch_matches_per_projection_ldlq_step():
    root = Path(__file__).resolve().parents[2]
    code = f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); import {Path(__file__).stem} as t; t._checks()"
    proc = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=3600)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else None
    cases, failures = run_matrix()
    summary = dict(device=torch.cuda.get_device_name(0), capability=torch.cuda.get_device_capability(0),
                   cases=len(cases), failures=len(failures), detail=cases)
    if out:
        Path(out).write_text(json.dumps(summary, indent=1))
    print(json.dumps(dict(cases=len(cases), failures=failures), indent=1))
    sys.exit(1 if failures else 0)
