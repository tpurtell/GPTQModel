# SPDX-License-Identifier: Apache-2.0
import weakref

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize


def test_offload_boundary_and_ergo_head_owners():
    assert quantize.exl3_cpu_offload_scratch_bytes(25000, 20000) == 0
    assert quantize.exl3_uses_cpu_offload(25000, 20001)
    inputs, outputs = 8192, 262144
    cells = inputs * outputs
    dense = cells * (4 + 4 + 2 + 4 + 4)
    tiles = cells // 256 * 4
    hessian = inputs**2 * 4
    assert quantize.exl3_cpu_offload_scratch_bytes(inputs, outputs, single_use=True) == dense + tiles + hessian
    assert quantize.exl3_cpu_offload_scratch_bytes(inputs, outputs, verbose=True) == dense + tiles + 3 * hessian + 4 * cells


def test_input_wide_cpu_hessian_counts_fp64_symmetry_temporaries():
    inputs, outputs = 131072, 4096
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
        quantize.quantize_exl3(weight, {"single_use": True}, {"devices": ["cuda:0"]}, False)


@pytest.mark.parametrize("transpose", [False, True])
def test_reconstruction_full_size_temporaries_do_not_overlap(monkeypatch, transpose):
    native_tile = quantize.tensor_core_perm("cpu").view(16, 16).float()
    reference = native_tile.sin().repeat(8, 4)
    error = native_tile.cos().repeat(8, 4)
    if transpose:
        reference, error = reference.T, error.T
    expected = {
        "error_sum_sq": error.square().sum().item(),
        "reference_sum_sq": reference.square().sum().item(),
        "mean_abs_error": error.abs().mean().item(),
        "max_abs_error": error.abs().max().item(),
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
    assert {k: metrics[k] for k in expected} == expected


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
