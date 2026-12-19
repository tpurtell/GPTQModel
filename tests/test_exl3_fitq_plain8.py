# SPDX-License-Identifier: Apache-2.0
"""FITQ plain8 on CUDA: one fused launch per lazy block, bit-identical to the per-column loop.

The fused path (``fitq_plain8_block``) must return the same codes, dequantized values and row scales as the
reference loop (``ldlq_plain8(..., reference=True)``) for every matrix: with and without the Hessian, with a
partial last block, all-zero rows (floor scale), clamped codes and a real quantize_fitq K8 package.
"""

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _case(seed, n_in, n_out, rows=4096, outliers=False):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(n_out, n_in, generator=g) * (0.02 + 0.03 * torch.rand(n_out, 1, generator=g))
    W[3] = 0.0                                                    # all-zero row: floor scale, code 128
    if outliers:
        W[7, ::17] *= 400.0                                       # row absmax far above the rest: clamps
    mix = torch.randn(n_in, n_in, generator=g) * torch.logspace(-1.5, 0.5, n_in)
    acts = torch.randn(rows, n_in, generator=g) @ mix / n_in ** 0.5
    H = (acts.T @ acts).double()
    H = 0.5 * (H + H.T)
    H.diagonal().add_(0.01 * H.diagonal().mean())
    return W.T.contiguous().cuda(), H.cuda()


def _same(a, b):
    for x, y in zip(a, b, strict=True):
        assert x.dtype == y.dtype and x.shape == y.shape
        assert torch.equal(x.view(torch.uint8) if x.is_floating_point() else x,
                           y.view(torch.uint8) if y.is_floating_point() else y)


@pytest.mark.parametrize("n_in, n_out, lazy", [(256, 384, 128), (200, 130, 128), (512, 2048, 128),
                                               (384, 256, 64)])
@pytest.mark.parametrize("hessian", [True, False])
def test_fused_plain8_matches_column_loop(n_in, n_out, lazy, hessian):
    weight, H = _case(n_in + n_out, n_in, n_out, outliers=True)
    H = H if hessian else None
    _same(F.ldlq_plain8(weight.clone(), H, lazy=lazy),
          F.ldlq_plain8(weight.clone(), H, lazy=lazy, reference=True))


def test_fused_plain8_refit_hessian_and_zero_row():
    weight, H = _case(5, 256, 256)
    raw = H.float()
    fused = F.ldlq_plain8(weight.clone(), H, H_refit=raw)
    _same(fused, F.ldlq_plain8(weight.clone(), H, H_refit=raw, reference=True))
    _, u8, s = fused
    assert float(s[3]) == F.SCALE_FLOOR and bool((u8[:, 3] == 128).all())


def test_quantize_fitq_k8_package_is_unchanged(monkeypatch):
    g = torch.Generator().manual_seed(11)
    n = 256
    W = torch.randn(n, n, generator=g) * (0.02 + 0.03 * torch.rand(n, 1, generator=g))
    acts = torch.randn(4096, n, generator=g) @ (torch.randn(n, n, generator=g) * torch.logspace(-1.5, 0.5, n))
    raw = {"H": acts.T @ acts, "count": 4096}
    fused, fused_metrics = F.quantize_fitq_layer({"p": W}, {"p": raw}, 8, rotation=(128, 128), device="cuda:0")
    reference = F.ldlq_plain8
    monkeypatch.setattr(F, "ldlq_plain8", lambda *a, **k: reference(*a, **k, reference=True))
    loop, loop_metrics = F.quantize_fitq_layer({"p": W}, {"p": raw}, 8, rotation=(128, 128), device="cuda:0")
    assert fused.keys() == loop.keys()
    for key in fused:
        assert torch.equal(fused[key].reshape(-1).view(torch.uint8), loop[key].reshape(-1).view(torch.uint8)), key
    assert fused_metrics == loop_metrics


def test_fused_plain8_reads_a_column_major_factor():
    weight, H = _case(9, 256, 256)
    loop = F.ldlq_plain8(weight.clone(), H, reference=True)
    # The reverse-Cholesky solve hands back a column-major factor; the kernel reads U through its strides.
    from gptqmodel.exllamav3.ext import exllamav3_ext as ext
    n_out, n_in = weight.shape[1], weight.shape[0]
    W = weight.T.contiguous().clone()
    s = F._floor_row_scale(W.abs().amax(1, keepdim=True) / 127.0)
    U = torch.randn(n_in, n_in, device="cuda").triu_() + 4 * torch.eye(n_in, device="cuda")
    outs = []
    for factor in (U.contiguous(), U.T.contiguous().T):
        u8 = torch.empty((n_out, n_in), dtype=torch.uint8, device="cuda")
        Q, E = torch.empty_like(W), torch.empty((n_out, 128), device="cuda")
        ext.fitq_plain8_block(W, s, factor, u8, Q, E, 0, 128)
        outs.append((u8[:, :128], Q[:, :128], E))             # the block's columns; the rest are unwritten
    _same(outs[0], outs[1])
    assert loop[1].shape == (n_in, n_out)


def test_fused_plain8_refuses_bad_geometry():
    from gptqmodel.exllamav3.ext import exllamav3_ext as ext
    W = torch.zeros(4, 256, device="cuda")
    s = torch.ones(4, 1, device="cuda")
    u8 = torch.empty(4, 256, dtype=torch.uint8, device="cuda")
    Q = torch.empty_like(W)
    with pytest.raises(RuntimeError):
        ext.fitq_plain8_block(W, s, None, u8, Q, None, 0, 200)          # wider than one lazy block
    with pytest.raises(RuntimeError):
        ext.fitq_plain8_block(W.T, s, None, u8, Q, None, 0, 128)        # not contiguous


@pytest.mark.parametrize("blocked", ["rocm", "extension"])
def test_plain8_falls_back_to_the_loop_without_an_nvidia_device_or_the_extension(monkeypatch, blocked):
    """HIP reports ``is_cuda`` too, and the JIT extension may be missing: both run the column loop."""
    from gptqmodel import extension
    from gptqmodel.exllamav3 import ext
    weight, H = _case(13, 256, 256)
    fused = F.ldlq_plain8(weight.clone(), H)
    assert F._plain8_fused(weight, 128)
    if blocked == "rocm":
        monkeypatch.setattr(extension, "_host_is_rocm", lambda: True)
    else:
        monkeypatch.setattr(ext, "exllamav3_runtime_available", lambda: False)

    def launched(*args):
        raise AssertionError("the NVIDIA kernel ran")
    monkeypatch.setattr(type(ext.exllamav3_ext), "fitq_plain8_block", launched)
    _same(F.ldlq_plain8(weight.clone(), H), fused)


def test_plain8_kernel_takes_only_fp32_cuda_matrices_and_its_block_width():
    weight = torch.zeros(256, 8, device="cuda")
    assert F._plain8_fused(weight, 128) and not F._plain8_fused(weight, 129)
    assert not F._plain8_fused(weight.half(), 128) and not F._plain8_fused(weight.double(), 128)
    assert not F._plain8_fused(weight.cpu(), 128)
