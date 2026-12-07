# SPDX-License-Identifier: Apache-2.0
import math
import weakref

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize


def test_offload_boundary_and_ergo_head_owners():
    assert quantize.exl3_cpu_offload_scratch_bytes(25000, 20000) == 0
    assert quantize.exl3_uses_cpu_offload(25000, 20001)
    inputs, outputs = 8192, 262144
    cells = inputs * outputs
    dense = cells * (4 + 2 + 4 + 4)
    tiles = cells // 256 * 4
    hessian = inputs**2 * 4
    assert quantize.exl3_cpu_offload_scratch_bytes(inputs, outputs, single_use=True) == dense + tiles + hessian
    assert quantize.exl3_cpu_offload_scratch_bytes(
        inputs, outputs, single_use=True, return_weight_q=True
    ) == dense + tiles + hessian + 4 * cells
    assert quantize.exl3_cpu_offload_scratch_bytes(inputs, outputs, verbose=True) == dense + tiles + 3 * hessian + 8 * cells
    for dims in ((True, 8), (8, False)):
        with pytest.raises(TypeError):
            quantize.exl3_uses_cpu_offload(*dims)


@pytest.mark.parametrize("inputs,outputs", [(131072, 4096), (32768, 8192)])
def test_input_wide_cpu_hessian_counts_fp64_symmetry_temporaries(inputs, outputs):
    assert quantize.exl3_cpu_offload_scratch_bytes(
        inputs, outputs, single_use=True, cpu_hessian=True
    ) == inputs**2 * (4 + 4 * 8)


def test_quantize_entry_refuses_insufficient_host_memory_before_stream_setup(monkeypatch):
    from gptqmodel.exllamav3.modules.quant.exl3_lib import host_memory

    required = quantize.exl3_cpu_offload_scratch_bytes(8192, 262144, single_use=True)
    monkeypatch.setattr(host_memory, "_POOL", host_memory._HostPool(lambda: required - 1))
    # Shape-only matrix: denial must occur before any attempted allocation or CUDA work.
    weight = torch.empty(8192, 262144, device="meta")
    with pytest.raises(MemoryError, match=f"requires {required} bytes"):
        quantize.quantize_exl3(weight, {"single_use": True}, {"devices": ["cuda:0"], "K": 4, "codebook": "mcg"}, False)


def test_explicit_null_swap_keeps_cpu_hessian_admission_below_offload_threshold(monkeypatch):
    from gptqmodel.exllamav3.modules.quant.exl3_lib import host_memory

    rows, cols = 32768, 8192
    required = quantize.exl3_cpu_offload_scratch_bytes(rows, cols, cpu_hessian=True, single_use=True)
    monkeypatch.setattr(host_memory, "_POOL", host_memory._HostPool(lambda: required - 1))
    weight = torch.empty(rows, cols, device="meta")
    cpu = quantize.tensor_core_perm("cpu")
    with pytest.raises(MemoryError, match=f"requires {required} bytes"):
        quantize.quantize_exl3(weight, {"H": cpu, "H_swap_device": None, "single_use": True},
                               {"devices": ["cuda:0"], "K": 4, "codebook": "mcg"}, False)


@pytest.mark.parametrize("transpose", [False, True])
def test_reconstruction_full_size_temporaries_do_not_overlap(monkeypatch, transpose):
    native_tile = quantize.tensor_core_perm("cpu").view(16, 16).float()
    reference = native_tile.sin().repeat(8, 4)
    error = native_tile.cos().repeat(8, 4)
    if transpose:
        reference, error = reference.T, error.T
    rows, cols = error.shape
    error_sq = error.square()
    e_sse, w_sse = error_sq.sum().item(), reference.square().sum().item()
    tile_sse = error_sq.reshape(rows // 16, 16, cols // 16, 16).sum((1, 3)).flatten()
    quantiles = torch.quantile(tile_sse, torch.tensor([0.5, 0.9, 0.99, 0.999])).tolist()
    values, indices = torch.topk(tile_sse, 16)
    expected = {
        "domain": "regularized_exl3_search_space", "shape": [rows, cols],
        "element_count": error.numel(), "error_sum_sq": e_sse, "reference_sum_sq": w_sse,
        "mse": e_sse / error.numel(), "nmse": e_sse / w_sse,
        "relative_frobenius": math.sqrt(e_sse / w_sse),
        "mean_abs_error": error.abs().mean().item(), "max_abs_error": error.abs().max().item(),
        "reference_finite": True, "error_finite": True,
        "tile_shape": [16, 16], "tile_count": tile_sse.numel(),
        "tile_sse_sum": tile_sse.sum().item(), "tile_sse_max": tile_sse.max().item(),
        "tile_sse_percentiles": dict(zip(("p50", "p90", "p99", "p99_9"), quantiles)),
        "worst_tiles": [
            {"row": index // (cols // 16), "column": index % (cols // 16), "sse": value}
            for index, value in zip(indices.tolist(), values.tolist())
        ],
    }
    live = []
    def observe(fn):
        def checked(tensor, *args, **kwargs):
            result = fn(tensor, *args, **kwargs)
            if result.shape == reference.shape:
                assert all(owner() is None for owner in live)
                live.append(weakref.ref(result))
            return result
        return checked
    with monkeypatch.context() as m:
        for name in ("square", "abs"):
            m.setattr(torch.Tensor, name, observe(getattr(torch.Tensor, name)))
        metrics = quantize.reconstruction_error_metrics(error, reference)
    assert len(live) == 3
    assert metrics == expected


@pytest.mark.parametrize("limit", [7, 64])
@pytest.mark.parametrize("nonfinite", [None, float("inf"), float("-inf"), float("nan")])
def test_finiteness_uses_bounded_slices_and_finds_last_element(monkeypatch, limit, nonfinite):
    tensor = quantize.tensor_core_perm("cpu").float().view(16, 16).T
    if nonfinite is not None:
        tensor[-1, -1] = nonfinite
    finite = torch.isfinite
    def bounded(block):
        assert block.numel() <= limit
        return finite(block)
    monkeypatch.setattr(torch, "isfinite", bounded)
    assert quantize._all_finite(tensor, limit) == (nonfinite is None)


def test_packed_only_quantizer_releases_dense_output_before_diagnostics(monkeypatch):
    # Exercise the production body on a native tile. Replace accelerator-only
    # stages with tile outputs to observe the lifetime at the diagnostics call.
    weight = quantize.tensor_core_perm("cpu").float().view(16, 16)
    signs = weight[:, :1].sign()
    signs[0] = 1
    monkeypatch.setattr(quantize, "prepare_capture_H", lambda *a, **kw: (True, signs, signs, signs))
    monkeypatch.setattr(quantize, "regularize", lambda w, su, sv, *a, **kw: (False, w, 1., 0., su, sv))
    monkeypatch.setattr(quantize, "finalize_capture_H", lambda *a, **kw: (True, weight, None, signs, signs))
    monkeypatch.setattr(quantize, "pack_trellis", lambda indices, args: indices)
    owners = []
    def encode(w, *args):
        q = w.clone()
        owners.append(weakref.ref(q))
        return q, w.short()
    monkeypatch.setattr(quantize, "fallback_quant", encode)
    metrics = quantize.reconstruction_error_metrics
    def observed(*args):
        assert owners[0]() is None
        return metrics(*args)
    monkeypatch.setattr(quantize, "reconstruction_error_metrics", observed)
    result, _, packed = quantize._quantize_exl3_body(
        weight, {"finalized": True, "count": 1}, {"devices": ["cpu"], "seed": 787, "K": 4, "codebook": "3inst"}, False,
    )
    assert result is None
    assert torch.equal(packed["trellis"], weight.short())
