# SPDX-License-Identifier: Apache-2.0
"""Independent Torch checks for EXL3 expert preparation."""

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as Q
from gptqmodel.quantization.config import EXL3Config


DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def test_search_config():
    assert EXL3Config().search_options() == {}
    options = dict(batch_ldl=True, g_scale_mode="fast_batch", ldlq_drift=True)
    config = EXL3Config(**options)
    assert config.search_options() == options
    assert options.items() <= config.to_dict().items()
    with pytest.raises(ValueError, match="g_scale_mode"):
        EXL3Config(g_scale_mode="auto")


def _capture(H):
    return dict(H=H, count=1, single_use=True, finalized=False)


@pytest.mark.parametrize("device", DEVICES)
def test_fp64_batch_and_non_pd(device):
    gen = torch.Generator().manual_seed(122)
    x = torch.randn(3, 256, 64, generator=gen)
    h = (x @ x.mT).to(device)
    h[1, 0, 0] = -10000
    scales = torch.randn(3, 256, 1, generator=gen).to(device)
    captures = [_capture(item.clone()) for item in h]
    arguments = [dict(batch_ldl=True, sigma_reg=0.01 * (i + 1)) for i in range(3)]
    for data, args in zip(captures, arguments):
        Q.prepare_capture_H(data, args, False, torch.Generator(device=device).manual_seed(1))
    Q._prefactor_private(captures, scales, arguments)
    # Sylvester matrix, independent of the production Hadamard cache.
    had = torch.ones(1, 1, dtype=torch.float64, device=device)
    for _ in range(7):
        had = torch.cat((torch.cat((had, had), 1), torch.cat((had, -had), 1)))
    rotation = torch.block_diag(had, had) * (128 ** -0.5)
    for i, (data, args) in enumerate(zip(captures, arguments)):
        fallback, stored, factor, _, _ = Q.finalize_capture_H(data, args, False, su_scale=scales[i])
        assert torch.equal(stored, stored.T)
        assert args["hessian_symmetry_restoration"] == Q.EXL3_HESSIAN_SYMMETRY_CONTRACT
        u = torch.diag(scales[i, :, 0].double())
        scaled = u @ h[i].double() @ u
        scaled.diagonal().add_(args["sigma_reg"] * scaled.diagonal().mean())
        expected = rotation @ scaled @ rotation.T
        torch.testing.assert_close(stored, expected.float().cpu(), atol=1e-6, rtol=1e-6)
        if i == 1:
            assert fallback and factor is None
            continue
        assert not fallback
        chol = torch.linalg.cholesky(expected.float().double())
        blocks = [torch.linalg.inv(chol[j:j+16, j:j+16]) for j in range(0, 256, 16)]
        reference = chol @ torch.block_diag(*blocks)
        reference.diagonal().zero_()
        torch.testing.assert_close(factor, reference.float(), rtol=1e-6, atol=1e-6)


def test_oom_retries_from_unmodified_capture(monkeypatch):
    h = torch.eye(128)
    data = _capture(h.clone())
    args = dict(batch_ldl=True)
    _, signs, _, _ = Q.prepare_capture_H(data, args, False)

    def fail(*args):
        raise torch.OutOfMemoryError("test workspace")

    monkeypatch.setattr(Q, "block_ldl_batch", fail)
    Q._prefactor_private([data], [signs], [args])
    assert not data["finalized"] and torch.equal(data["H"], h)
    fallback, stored, factor, _, _ = Q.finalize_capture_H(data, args, False, su_scale=signs)
    assert not fallback
    torch.testing.assert_close(stored, h * 1.025, atol=1e-6, rtol=1e-6)
    assert factor.abs().max() < 1e-6
    monkeypatch.setattr(Q, "g_scale_search_batch", fail)
    monkeypatch.setattr(Q, "g_scale_gss", lambda *a, **kw: (1.25, torch.tensor(0.5)))
    args.update(g_scale_mode="fast_batch", devices=["cpu"], codebook="mcg", K=2)
    assert Q._search_scales([h], [args]) == [(1.25, 0.5)]


@pytest.mark.parametrize("device", DEVICES)
def test_stratification_extremes_and_population(device):
    values = torch.arange(1, 65, dtype=torch.float32, device=device)
    values[[2, 19, 60]] = values.new_tensor([500, 501, 502])
    weight = values.reshape(8, 8).repeat_interleave(16, 0).repeat_interleave(16, 1)
    state = torch.get_rng_state()
    tiles, counts = Q._stratified_tiles(weight, 714)
    assert torch.equal(state, torch.get_rng_state())
    assert torch.equal(tiles, Q._stratified_tiles(weight, 714)[0])
    assert counts.sum() == 64
    assert tiles[-3:, 0].tolist() == [500, 501, 502]
    assert counts[-3:].tolist() == [1, 1, 1]
    for i, tile in enumerate(tiles[:-3]):
        ordinary = values[values < 500]
        assert tile[0] in ordinary[i * 61 // 8:(i + 1) * 61 // 8]


@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
def test_one_encode_per_batch_and_drift(codebook, monkeypatch):
    calls = []

    def encode(tiles, bits, workspace):
        calls.append(tiles.shape)
        return tiles.round(), workspace.indices

    args = dict(codebook=codebook, K=2, devices=["cpu"], g_scale_mode="fast_batch")
    monkeypatch.setattr(Q.codebook_for_quant_args(args), "encode_tiles", encode)
    weights = [torch.full((128, 128), x) for x in (0.875, 1.125)]
    result = Q._search_scales(weights, [args, dict(args, ldlq_drift=True)])
    assert calls == [(54, 256)]
    center = 0.95 if codebook == "mcg" else 1.0
    for i, (scale, mse) in enumerate(result):
        probes = torch.tensor([center - .15, center, center + .15])
        value = weights[i][0, 0]
        errors = ((value * probes).round() / probes - value).square().double()
        coefficients = torch.linalg.solve(torch.stack((probes.double() ** 2, probes.double(),
                                                        torch.ones_like(probes)), 1), errors)
        optimum = float(-coefficients[1] / (2 * coefficients[0]))
        if not probes[0] <= optimum <= probes[2]:
            optimum = float(probes[errors.argmin()])
        assert scale == pytest.approx(optimum * (1.018 if i else 1), abs=1e-6)
        assert mse == pytest.approx(errors.min().item(), abs=1e-6)


def test_scale_boundary_and_nonfinite():
    assert Q._scale_fit([1, 1, 1], 1, .1) == 1
    assert Q._scale_fit([1, 2, 1], 1, .1) == .9
    assert Q._scale_fit([4, 1, 0], 1, .1) == 1.1
    with pytest.raises(RuntimeError, match="non-finite"):
        Q._scale_fit([1, float("nan"), 3], 1, .1)


@pytest.mark.parametrize("device", DEVICES)
def test_prepare_chunk_matches_per_item_with_private_rng(monkeypatch, device):
    # Rotation, sampling, joint search and the factor cache must agree across batch boundaries.
    def encode(tiles, bits, workspace):
        return tiles.round(), workspace.indices

    gen = torch.Generator().manual_seed(701)
    weights = torch.randn(2, 128, 128, generator=gen).to(device)
    x = torch.randn(2, 256, 128, generator=gen)
    hessians = (x.mT @ x).to(device)

    def entries():
        return [(w.clone(), _capture(h.clone()), dict(codebook="mcg", K=3, devices=[device], seed=i,
                                                    g_scale_mode="fast_batch", batch_ldl=True, apply_out_scales=None))
                for i, (w, h) in enumerate(zip(weights, hessians))]

    monkeypatch.setattr(Q.codebook_for_quant_args(entries()[0][2]), "encode_tiles", encode)
    together = Q._prepare_trellis_chunk(entries())
    for expected, actual in zip([Q._exl3_prepare(*entry, None) for entry in entries()], together):
        assert not actual["q_fallback"] and actual["hessian_uses_su_scale"]
        assert expected["g_scale"] == actual["g_scale"]
        for key in ("H", "L", "su", "sv", "weight_r"):
            torch.testing.assert_close(expected[key], actual[key], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("covariance", ["identity", "correlated"])
def test_fitq_uses_batched_private_factors(covariance):
    """Deferred FITQ factors, prefactored as one private batch, are the factors each matrix takes on its own. An
    identity Hessian stays diagonal through the sign and Hadamard rotation (L = 0); a correlated one does not, and the
    batched L must still equal the direct one."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq

    g = torch.Generator().manual_seed(42)
    inputs = torch.randn(2, 128, 128, generator=g)
    X = torch.randn(512, 128, generator=g) @ (torch.eye(128) + 0.3 * torch.randn(128, 128, generator=g) / 128 ** 0.5)
    H = torch.eye(128) if covariance == "identity" else X.T @ X / 512

    def arguments():
        return [dict(K=3, devices=["cpu"], seed=7, batch_ldl=True, rotation=(128, 128)) for _ in inputs]
    code = fitq.code_for_width(3)
    captures, args = [_capture(H.clone()) for _ in inputs], arguments()
    states = [fitq._fitq_prepare(w.clone(), d, a, code, defer_factor=True) for w, d, a in zip(inputs, captures, args)]
    Q._prefactor_private(captures, [s["su"] for s in states], args)
    direct = [fitq._fitq_prepare(w.clone(), _capture(H.clone()), a, code) for w, a in zip(inputs, arguments())]
    for state, data, a, alone in zip(states, captures, args, direct):
        assert data["finalized"]
        fitq._finish_fitq_prepare(state, data, a, False)
        assert not state["q_fallback"] and data["L"] is None
        assert bool((state["su"].abs() == 1).all())
        assert torch.equal(state["su"], alone["su"]) and torch.equal(state["L"], alone["L"])
        if covariance == "identity":
            assert state["L"].abs().max() < 1e-6
        else:
            assert state["L"].abs().max() > 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_stratified_sample_uses_tensor_core_layout(device):
    weight = torch.arange(128 * 128, dtype=torch.float32, device=device).reshape(128, 128)
    sample, _ = Q._stratified_tiles(weight, 123)
    expected = Q.tile_core_permute(weight[-16:], 8)
    assert torch.equal(sample[-1], expected[-1])


@pytest.mark.parametrize("name", ["batch_ldl", "ldlq_drift"])
@pytest.mark.parametrize("value", [1, "true"])
def test_config_boolean_types(name, value):
    with pytest.raises(ValueError, match="booleans"):
        EXL3Config(**{name: value})


@pytest.mark.parametrize("book", ["fitq", "3inst"])
def test_unsupported_scale_options(book):
    assert EXL3Config(codebook=book, batch_ldl=True).search_options() == {"batch_ldl": True}
    for options in (dict(g_scale_mode="fast_batch"), dict(ldlq_drift=True)):
        with pytest.raises(ValueError, match="mcg or mul1"):
            EXL3Config(codebook=book, **options)
    with pytest.raises(ValueError, match="mcg or mul1"):
        Q.g_scale_search_batch([torch.eye(16)], [dict(codebook=book, K=2)])


def test_scale_batch_validation():
    w = torch.eye(16)
    args = dict(codebook="mcg", K=2)
    for weights, arguments in [
        ([], []), ([w], []), ([w, w], [args]), ([w], [dict(codebook="mcg")]),
        ([w, w], [args, dict(args, K=3)]), ([w, w], [args, dict(args, codebook="mul1")]),
        ([w, w.to("meta")], [args, args]),
    ]:
        with pytest.raises(ValueError, match="scale search"):
            Q.g_scale_search_batch(weights, arguments)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_reject_nonfinite_hessians(bad):
    h = torch.eye(128)
    h[0, 0] = bad
    with pytest.raises(ValueError, match="non-finite"):
        Q.block_ldl_batch(h[None])
    capture = _capture(h)
    args = dict(batch_ldl=True)
    with pytest.raises(ValueError, match="non-finite"):
        Q._prefactor_private([capture], [torch.ones(128, 1)], [args])
    assert not capture["finalized"] and "hessian_symmetry_correction_max_abs" not in args


def test_fp64_factor_storage():
    x = torch.randn(2, 32, 64, generator=torch.Generator().manual_seed(33), dtype=torch.float64)
    h = x @ x.mT
    h[1, 0, 0] = -1
    factor, failed = Q.block_ldl_batch(h)
    assert failed is None and factor.is_contiguous()
    assert factor.untyped_storage().nbytes() == factor.nbytes
    chol = torch.linalg.cholesky(h[0])
    reference = chol @ torch.block_diag(torch.linalg.inv(chol[:16, :16]), torch.linalg.inv(chol[16:, 16:]))
    torch.testing.assert_close(factor, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("tiles", [1, 2, 8])
def test_zero_weight_sampling(tiles):
    sample, counts = Q._stratified_tiles(torch.zeros(16, 16 * tiles), 38)
    assert counts.sum() == tiles and (counts > 0).all()
    assert not sample.any()


@pytest.mark.parametrize("device", DEVICES)
def test_fitq_batch_packed_signs_and_fallback(monkeypatch, device):
    from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq

    # Admit the Torch CPU encoder to the same chunk path as the native CUDA encoder.
    if device == "cpu":
        monkeypatch.setattr(fitq, "_batch_key", lambda w, a, codes: (4, 2, 128, 128, (128, 128), "cpu"))
    gen = torch.Generator().manual_seed(53)
    weights = torch.randn(2, 128, 128, generator=gen).to(device)
    captures = [_capture(torch.eye(128, device=device)) for _ in weights]
    captures[1]["H"][0, 0] = -1
    args = [dict(K=4, devices=[device], seed=7, batch_ldl=True, fitq_keep=2, rotation=(128, 128)) for _ in captures]
    results = fitq.quantize_fitq_many(list(zip(weights, captures, args)), max_batch_bytes=1 << 22)
    for index, (_, _, packed) in enumerate(results):
        assert args[index]["q_fallback"] == bool(index)
        assert (packed["svh"].abs() == 1).all() and torch.equal(packed["svh"], results[0][2]["svh"])
        # suh: the shared input sign stream, stored as is
        assert (packed["suh"].abs() == 1).all() and torch.equal(packed["suh"], results[0][2]["suh"])
