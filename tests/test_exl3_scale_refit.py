# SPDX-License-Identifier: Apache-2.0
"""Post-LDLQ scale refit (exl3_lib/refit.py, fitq.refit_row_scales) against an independent FP64 Torch oracle.

The oracle works on dense dequantized matrices in the original basis and shares no code with the refit: its own
Sylvester Hadamard, the raw covariance, and the reconstruction written out as diag(suh) Q Wq Q diag(svh). The CPU
tests cover the refit math; the CUDA tests run the shipped quantizers for every codebook.
"""

import dataclasses
import math

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F
from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as Q
from gptqmodel.exllamav3.modules.quant.exl3_lib import refit as R
from gptqmodel.exllamav3.modules.quant.exl3_lib.codebooks import get_codebook
from gptqmodel.utils import glm5_core
from gptqmodel.utils.exl3_projection_checkpoint import canonical_json_bytes


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
REG = 0.025
CASES = [(book, bits) for book in ("mcg", "mul1", "3inst") for bits in (2, 3, 4, 6, 8)]
# Every FITQ trellis code (plain8 refits inside its LDLQ): the codebook's own FITQp table and the Q2 / SyAv codes.
FITQ_CODES = [code for code in F.CODES_BY_ID.values() if code is not F.PLAIN8]
# The FITQ packages the shipped quantizer writes: (codebook, bits, code table). The `fitq` codebook writes FITQp;
# the Q2 and SyAv tables encode through fitq.quantize_fitq(codes=...).
FITQ_TABLES = {"fitqp": F.FITQP_CODES, "q2": F.Q2_CODES, "syav": F.SYAV_CODES}
FITQ_PACKAGES = ([("fitq", bits, "fitqp") for bits in (2, 2.5, 3, 4, 6)]
                 + [("fitq", bits, table) for table in ("q2", "syav") for bits in (2, 3)])


def _fitq_decoder(code):
    """The FP32 reference decoder of one FITQ code: (trellis, row scales) -> rotated matrix."""
    return lambda trellis, srow: F.reconstruct_rotated(trellis, srow, code)


def _fitq_tiles(code, k, n, g):
    return torch.randint(-2 ** 15, 2 ** 15, (k // 16, n // 16, code.tile_width), generator=g, dtype=torch.int16)


ROW_CODE = F.Q3K2                       # FITQp's 2-bit code
ROW_DECODE = _fitq_decoder(ROW_CODE)


def _rotation(size):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < 128:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return torch.block_diag(*[h / math.sqrt(128)] * (size // 128))


def _problem(k=128, n=256, seed=1, noise=0.15, su_scale=1.0, sv_scale=1.0, dead=0, su_ends=None):
    """One encoded matrix with spread scales, a correlated covariance and a reconstruction whose rows and columns
    are biased, so that a refit has something to find."""
    g = torch.Generator().manual_seed(seed)
    wr = torch.randn(k, n, generator=g)
    wq = (wr + noise * torch.randn(k, n, generator=g)) * (1 + 0.05 * torch.randn(k, 1, generator=g))
    su = (torch.randn(k, 1, generator=g).sign() * torch.exp(0.5 * torch.randn(k, 1, generator=g))).float() * su_scale
    sv = (torch.randn(1, n, generator=g).sign() * torch.exp(0.3 * torch.randn(1, n, generator=g))).float() * sv_scale
    if su_ends is not None:
        su[:2, 0] = torch.tensor(su_ends)
    if dead:
        sv[:, -dead:] = 0
    X = torch.randn(4 * k, k // 2, generator=g, dtype=torch.float64) @ torch.randn(k // 2, k, generator=g,
                                                                                  dtype=torch.float64)
    X += 0.3 * torch.randn(4 * k, k, generator=g, dtype=torch.float64)
    cov = X.T @ X / len(X)
    rms = float(su.double().square().mean().sqrt())
    s = (su.double() / rms).flatten()
    rot = _rotation(k)
    damped = s[:, None] * cov * s[None, :]
    reg = REG * float(damped.diagonal().mean())
    H = rot @ (damped + reg * torch.eye(k, dtype=torch.float64)) @ rot
    H = (0.5 * (H + H.T)).float()
    # The covariance H_t really stands for, after its FP32 storage.
    G = rot @ H.double() @ rot - reg * torch.eye(k, dtype=torch.float64)
    return {"wr": wr, "wq": wq, "su": su, "sv": sv, "H": H, "reg": reg, "G": 0.5 * (G + G.T), "s": s}


def _oracle(p, su, sv):
    """tr(dW^T cov dW) / rms(su)^2 for dense W and its reconstruction, dW divided by the original s = su / rms(su)."""
    left, right = _rotation(p["wr"].shape[0]), _rotation(p["wr"].shape[1])
    target = p["su"].double() * (left @ p["wr"].double() @ right) * p["sv"].double()
    actual = su.double().reshape(-1, 1) * (left @ p["wq"].double() @ right) * sv.double().reshape(1, -1)
    delta = (target - actual) / p["su"].double()
    return float(torch.trace(delta.T @ p["G"] @ delta))


def _refit(p, iterations, device="cpu"):
    return R.refit_exl3_scales(p["wr"].clone().to(device), p["wq"].clone().to(device), p["su"].to(device),
                               p["sv"].to(device), p["H"].to(device), reg_addend=p["reg"], iterations=iterations,
                               device=torch.device(device), had_k=128, had_n=128)


def _as_off(metrics):
    """The metrics of the package without the refit, from those of an encode with it."""
    return {key: value for key, value in metrics.items() if key != "scale_refit"} | metrics["scale_refit"]["plain"]


def _is_fp16(x):
    return torch.equal(x.to(torch.float16).to(x.dtype), x)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("k,n,noise", [(128, 256, 0.3), (256, 128, 0.1), (256, 384, 0.01)])
def test_refit_lowers_the_oracle_error_monotonically_on_the_fp16_scales(device, k, n, noise):
    p = _problem(k, n, seed=k + n, noise=noise)
    plain = _oracle(p, p["su"].half(), p["sv"].half())
    previous = plain
    for iterations in (1, 2, 4):
        r = _refit(p, iterations, device)
        su, sv = r.su.cpu(), r.sv.cpu()
        assert r.status == "ok" and 1 <= r.accepted <= 2 * iterations
        assert su.shape == p["su"].shape and sv.shape == p["sv"].shape and _is_fp16(su) and _is_fp16(sv)
        error = _oracle(p, su, sv)
        assert r.error_before == pytest.approx(plain, rel=1e-6)
        assert r.error_after == pytest.approx(error, rel=1e-6)
        assert error < plain and error <= previous * (1 + 1e-9)
        previous = error


def test_every_accepted_step_strictly_lowers_the_oracle_error(monkeypatch):
    p = _problem(seed=9)
    cast = []
    original = R._Problem.difference

    def spy(self, a, b):
        change = original(self, a, b)
        cast.append((a, b, float(change)))
        return change
    monkeypatch.setattr(R._Problem, "difference", spy)
    _refit(p, 6)
    assert cast
    su = p["su"].double().flatten()
    for (rho_a, s_a), (rho_b, s_b), change in cast:
        before, after = _oracle(p, su * rho_b, s_b), _oracle(p, su * rho_a, s_a)
        assert change == pytest.approx(after - before, rel=1e-6, abs=1e-9 * before)
        assert torch.equal((su * rho_a).float().half().float(), (su * rho_a).float())     # evaluated on FP16 values


def test_half_steps_match_dense_fp64_solutions():
    p = _problem(128, 128, seed=3)
    P = R._Problem(p["wr"], p["wq"], p["su"], p["sv"], p["H"], p["reg"], torch.device("cpu"), 128, 128)
    ones, sv = torch.ones(128, dtype=torch.float64), p["sv"].double().flatten()
    left = _rotation(128)
    target = left @ p["wr"].double() @ left * sv
    basis = left @ p["wq"].double() @ left
    G = p["G"]
    expected_sv = torch.stack([(basis[:, j] @ G @ target[:, j]) / (basis[:, j] @ G @ basis[:, j]) for j in range(128)])
    ratio = (expected_sv / sv).clamp(0.5, 2.0)
    torch.testing.assert_close(P.sv_step(ones, sv), sv * ratio, rtol=1e-6, atol=1e-9)

    # su: the normal equations of min_d tr(X^T G X), X = target - (1 + d) o current, built entry by entry.
    current = basis * sv
    A = torch.zeros(128, 128, dtype=torch.float64)
    b = torch.zeros(128, dtype=torch.float64)
    for j in range(128):
        q = current[:, j]
        A += torch.outer(q, q) * G
        b += q * (G @ (target[:, j] - q))
    d = torch.linalg.solve(A, b)
    assert float(d.abs().max()) < 0.5                     # inside the trust interval: the line search takes t = 1
    torch.testing.assert_close(P.su_step(ones, sv), 1 + d, rtol=1e-6, atol=1e-6)


def test_line_search_stays_in_the_trust_interval_and_still_descends():
    p = _problem(seed=4)
    p["wq"] = p["wq"] * torch.exp(1.5 * torch.randn(128, 1, generator=torch.Generator().manual_seed(1)))
    P = R._Problem(p["wr"], p["wq"], p["su"], p["sv"], p["H"], p["reg"], torch.device("cpu"), 128, 128)
    start = (torch.ones(128, dtype=torch.float64), p["sv"].double().flatten())
    rho = P.su_step(*start)
    assert float(rho.min()) >= 0.5 - 1e-12 and float(rho.max()) <= 2 + 1e-12
    assert float(rho.min()) < 0.5 + 1e-9 or float(rho.max()) > 2 - 1e-9        # the bound is active here
    assert float(P.objective(rho, start[1])) < float(P.objective(*start))


def test_a_fixed_point_keeps_the_original_tensors():
    p = _problem(noise=0.0)
    p["wq"] = p["wr"].clone()
    p["su"], p["sv"] = p["su"].half().float(), p["sv"].half().float()
    r = _refit(p, 4)
    assert r.status == "no_improvement" and r.accepted == 0 and r.error_before == r.error_after == 0.0
    assert torch.equal(r.su, p["su"]) and torch.equal(r.sv, p["sv"])


def test_dead_output_columns_stay_zero():
    r = _refit(_problem(dead=64), 3)
    assert r.accepted and bool((r.sv[:, -64:] == 0).all()) and bool((r.sv[:, :-64] != 0).all())


def test_exponent_shift_is_exact_and_minimal():
    one = torch.ones(4)
    assert R.fp16_exponent_shift(one, one) == 0
    assert R.fp16_exponent_shift(one * 2.0 ** -14, one * 65504) == 0                  # endpoints are representable
    assert R.fp16_exponent_shift(one * 2.0 ** -15, one) == 1
    assert R.fp16_exponent_shift(one, one * 2.0 ** -15) == -1
    assert R.fp16_exponent_shift(one * 2.0 ** 16, one) == -1
    assert R.fp16_exponent_shift(torch.zeros(4), one) == 0


@pytest.mark.parametrize("ends,shift", [((1e-7, 2e4), 1), ((2.0 ** -20, 2.0 ** 10), 5), ((2e4, 1e-7), 1)])
def test_exponent_shift_never_trades_a_subnormal_for_an_overflow(ends, shift):
    su, one = torch.tensor(ends), torch.ones(2)
    assert R.fp16_exponent_shift(su, one) == shift and R.fp16_exponent_shift(one, su) == -shift
    assert bool(torch.isfinite((su * 2.0 ** shift).half()).all())


@pytest.mark.parametrize("ends", [(1e-7, 2e4), (2.0 ** -20, 2.0 ** 10)])
def test_refit_works_on_scales_wider_than_the_normal_range(ends):
    p = _problem(seed=12, su_ends=ends)
    r = _refit(p, 2)
    assert r.status == "ok" and bool(torch.isfinite(r.su).all()) and _is_fp16(r.su) and _is_fp16(r.sv)
    assert r.error_after < r.error_before


def _indefinite(seed):
    """A rank-8 covariance, whose undamped Hessian is slightly indefinite once H_t is stored in FP32. With scales
    that are exact in FP16 the reconstruction differs from the target only where the covariance is zero, so
    the error left at the optimum is nothing but that round-off, of either sign."""
    p = _problem(128, 128, seed=seed)
    g = torch.Generator().manual_seed(100 + seed)
    X = torch.randn(8, 128, generator=g, dtype=torch.float64)
    damped, rot = X.T @ X / 8, _rotation(128)
    p["reg"] = REG * float(damped.diagonal().mean())
    p["H"] = (rot @ (damped + p["reg"] * torch.eye(128, dtype=torch.float64)) @ rot).float()
    G = rot @ p["H"].double() @ rot - p["reg"] * torch.eye(128, dtype=torch.float64)
    p["G"] = 0.5 * (G + G.T)
    p["su"], p["sv"], p["s"] = p["su"].sign(), p["sv"].sign(), p["su"].sign().double().flatten()
    unseen = torch.eye(128, dtype=torch.float64) - torch.linalg.pinv(X) @ X
    dense = rot @ p["wr"].double() @ rot + unseen @ torch.randn(128, 128, generator=g, dtype=torch.float64)
    p["wq"] = (rot @ (dense * 2.0 ** torch.randint(-1, 2, (1, 128), generator=g)) @ rot).float()
    return p


def test_round_off_below_zero_is_never_taken_for_a_fit(monkeypatch):
    proposed = []
    original = R._Problem.difference

    def spy(self, a, b):
        change = original(self, a, b)
        proposed.append(float(self.objective(*b)) + float(change))
        return change
    monkeypatch.setattr(R._Problem, "difference", spy)
    for seed in range(12):
        r = _refit(_indefinite(seed), 4)
        if r.accepted:
            assert 0.0 <= r.error_after < r.error_before
    assert min(proposed) < 0.0                      # the case exists: without the bound it would have been kept


def _finish(p, monkeypatch, **refit):
    """Phase 3 of the shared quantizer body on a hand-made encoded matrix, on the CPU; only the CUDA packer is cut."""
    monkeypatch.setattr(Q, "pack_trellis", lambda encoded, args: encoded)
    su_rms = float(p["su"].double().square().mean().sqrt())
    state = {"codebook": get_codebook("mcg"), "device": torch.device("cpu"), "weight_r": p["wr"].clone(),
             "weight_copy": None, "su": p["su"], "sv": p["sv"], "H": p["H"], "q_fallback": False,
             "apply_out_scales": True, "g_scale": 1.0, "scale_search_mse": 0.0, "su_rms": su_rms,
             "hessian_uses_su_scale": True, "count": 1024, "weight_q": p["wq"].clone(),
             "encoded_q": torch.zeros(1, dtype=torch.int16)}
    args = {"K": 4, "hessian_regularization_diagonal_addend": p["reg"], **refit}
    _, _, packed = Q._exl3_finish(state, args, False)
    return packed, args["error_metrics"], su_rms


@pytest.mark.parametrize("su_scale,su_ends,status", [(1.0, None, "ok"), (2.0 ** 18, None, "ok"),
                                                     (1.0, (1e-12, 1e12), "nonfinite_fp16_cast")])
def test_refit_metrics_are_strict_json_when_a_cast_overflows(monkeypatch, su_scale, su_ends, status):
    p = _problem(seed=6, su_scale=su_scale, su_ends=su_ends)
    packed, metrics, su_rms = _finish(p, monkeypatch, refit_scales=2)
    canonical_json_bytes(metrics)
    refit = metrics["scale_refit"]
    assert refit["status"] == status
    assert (refit["hessian_weighted_error_fp16_before"] is None) is (su_scale > 1 or su_ends is not None)
    assert (refit["hessian_weighted_error_fp16_after"] is None) is (status != "ok")
    if status == "ok":
        after = _oracle(p, packed["suh"], packed["svh"]) * su_rms ** 2
        assert metrics["hessian_weighted_error_numerator"] == pytest.approx(after, rel=1e-6)
        assert refit["hessian_weighted_error_fp16_after"] == metrics["hessian_weighted_error_numerator"]


def test_refit_never_reports_a_negative_error_as_ok(monkeypatch):
    checked = 0
    for seed in range(12):
        _, plain, _ = _finish(_indefinite(seed), monkeypatch)
        _, metrics, _ = _finish(_indefinite(seed), monkeypatch, refit_scales=4)
        assert metrics["hessian_metric_status"] == plain["hessian_metric_status"]
        if metrics["hessian_metric_status"] == "ok":
            checked += 1
            assert metrics["hessian_weighted_error_numerator"] >= 0 and metrics["reported_metric_value"] >= 0
    assert checked


@pytest.mark.parametrize("su_scale,sv_scale,baseline_finite",
                         [(2.0 ** -16, 64.0, True), (2.0 ** 18, 2.0 ** -8, False)])
def test_balancing_repairs_subnormal_and_overflowing_casts(su_scale, sv_scale, baseline_finite):
    p = _problem(seed=6, su_scale=su_scale, sv_scale=sv_scale)
    r = _refit(p, 2)
    assert r.status == "ok" and r.exponent_shift != 0 and math.isfinite(r.error_before) is baseline_finite
    for x in (r.su, r.sv):
        assert _is_fp16(x) and float(x.abs().min()) >= 2.0 ** -14 and bool(torch.isfinite(x).all())
    assert r.error_after == pytest.approx(_oracle(p, r.su, r.sv), rel=1e-6)
    # The same matrix with scales in range finds the same error (quadratic in sv): the shift itself costs nothing.
    assert r.error_after == pytest.approx(_refit(_problem(seed=6), 2).error_after * sv_scale ** 2, rel=1e-2)


@pytest.mark.parametrize("args,message", [({"plain_scales": 1, "refit_scales": 1}, "bool"),
                                          ({"plain_scales": True}, "needs refit_scales"),
                                          ({"plain_scales": True, "refit_scales": 0}, "needs refit_scales")])
def test_plain_scales_is_validated(args, message):
    with pytest.raises(ValueError, match=message):
        R.plain_scales_requested(args)
    weight = torch.randn(128, 128)
    raw = {"H": torch.eye(128), "count": 8, "finalized": False}
    with pytest.raises(ValueError, match="plain_scales"):
        glm5_core._projection_inputs(weight, raw, bits=4, seed=1, sigma=.025, device="cpu", codebook="mcg",
                                     apply_out_scales=None, fitq_keep=None, refit_scales=args.get("refit_scales", 0),
                                     plain_scales=args["plain_scales"])
    assert not R.plain_scales_requested({"refit_scales": 2}) and R.plain_scales_requested(
        {"refit_scales": 2, "plain_scales": True})
    # The FITQ finish steps validate it too, also when the refit itself is off.
    weight, trellis, srow, H, reg, sv = _row_case(dead=0)
    with pytest.raises(ValueError, match=message):
        F._refit_finished(args, weight, weight, trellis, srow, H, sv, decode=ROW_DECODE)


def test_the_trellis_finish_returns_the_plain_scales_and_their_error(monkeypatch):
    p = _problem(256, 256, seed=9, noise=0.3)
    off, off_metrics, _ = _finish(p, monkeypatch)
    refit, refit_metrics, _ = _finish(p, monkeypatch, refit_scales=2)
    both, both_metrics, _ = _finish(p, monkeypatch, refit_scales=2, plain_scales=True)
    assert refit_metrics["scale_refit"]["status"] == "ok" and both_metrics == refit_metrics
    assert {key: value for key, value in both.items() if not key.startswith("plain.")}.keys() == refit.keys()
    assert all(torch.equal(both[key], refit[key]) for key in refit)
    assert {key for key in both if key.startswith("plain.")} == {"plain.suh", "plain.svh"}
    assert all(torch.equal(both["plain." + key], off[key]) for key in ("suh", "svh"))
    assert not torch.equal(both["suh"], off["suh"])
    assert _as_off(refit_metrics) == off_metrics and refit_metrics != off_metrics
    assert "plain.suh" not in refit and "scale_refit" not in off_metrics


def _checked_outputs(monkeypatch, packed, metrics, **args):
    """glm5_core._projection_outputs with the tensor validator recorded instead of run."""
    seen = []
    monkeypatch.setattr(glm5_core, "validate_core_tensors",
                        lambda tensors, shape, codebook: seen.append(dict(tensors)) or {"bits": 4})
    base = {"quantizer_path": "hessian_ldlq", "hessian_metric_status": "ok", "hessian_sample_count": 8,
            "hessian_numerical_contract": glm5_core._HESSIAN_CONTRACT, "hessian_storage_dtype": "torch.float32",
            "hessian_transform_compute_dtype": "torch.float64", "reported_metric_value": .1,
            "hessian_weighted_error_numerator": .1, "hessian_weighted_reference_denominator": 1.0,
            "hessian_weighted_relative_error": .1}
    glm5_core._projection_outputs(packed, dict(args, error_metrics=dict(base, **metrics)), [128, 128], 8, 0, bits=4,
                                  codebook="mcg")
    return seen


def test_the_projection_api_checks_the_plain_scales(monkeypatch):
    stored = {"suh": torch.ones(128).half(), "svh": torch.ones(128).half(), "trellis": torch.zeros(8, 8, 64,
                                                                                                 dtype=torch.int16)}
    plain = {"plain.suh": torch.full((128,), 2.0).half(), "plain.svh": torch.ones(128).half()}
    refit = {"scale_refit": {"plain": {"reported_metric_value": .2, "hessian_weighted_error_numerator": .2,
                                       "hessian_weighted_relative_error": .2}}}
    seen = _checked_outputs(monkeypatch, stored | plain, refit, plain_scales=True)
    assert seen[0].keys() == stored.keys()                       # the refit package, then the plain one
    assert torch.equal(seen[1]["suh"], plain["plain.suh"]) and torch.equal(seen[1]["trellis"], stored["trellis"])
    good = {"reported_metric_value": .2, "hessian_weighted_error_numerator": .2,
            "hessian_weighted_relative_error": .2}
    refit = {"scale_refit": {"plain": good}}
    _checked_outputs(monkeypatch, stored | plain, refit, plain_scales=True)
    fitq = stored | {"fitq_srow": torch.ones(128).half()}
    _checked_outputs(monkeypatch, fitq | {"plain.fitq_srow": torch.ones(128).half()}, refit, plain_scales=True)
    on = {"plain_scales": True}
    for packed, metrics, args, message in (
            (stored | plain, refit, {}, "not asked for"),
            (stored, refit, on, "none that were"),
            (stored | {"plain.suh": plain["plain.suh"]}, refit, on, "exactly"),                  # half a pair
            (stored | plain | {"plain.trellis": stored["trellis"]}, refit, on, "exactly"),      # no code swaps
            (fitq | plain, refit, on, "exactly"),                                               # FITQ: the row scales
            (stored | {"plain.fitq_srow": torch.ones(128).half()}, refit, on, "exactly"),
            (stored | plain, {}, on, "no calibrated metrics"),
            (stored | plain, {"scale_refit": None}, on, "no calibrated metrics"),
            (stored | plain, {"scale_refit": {"plain": None}}, on, "no calibrated metrics"),
            (stored | plain, {"scale_refit": {"plain": dict(good, hessian_metric_status="undamped_cancellation")}},
             on, "no calibrated metrics"),
            *((stored | plain, {"scale_refit": {"plain": dict(good, **{key: bad})}}, on, f"invalid {key}")
              for key in good for bad in (float("nan"), -1e-9, None, True))):
        with pytest.raises(ValueError, match=message):
            _checked_outputs(monkeypatch, packed, metrics, **args)


@pytest.mark.parametrize("value", [-1, True, 1.5, "2", None])
def test_refit_scales_is_validated(value):
    with pytest.raises(ValueError, match="refit_scales"):
        R.scale_refit_iterations({"refit_scales": value})


def _fitq_oracle(p, codes, srow):
    delta = p["weight"].double() - codes.double() * srow.double()
    return (delta * (p["G"] @ delta)).sum(0)


@pytest.mark.parametrize("code", FITQ_CODES, ids=lambda code: code.name)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_fitq_row_refit_is_the_fp16_rounded_oracle_minimum_or_the_old_scale(code, device):
    g = torch.Generator().manual_seed(int(10 * code.rate))
    k, n = 128, 128
    trellis, decode = _fitq_tiles(code, k, n, g), _fitq_decoder(code)
    base = _problem(k, n, seed=21)
    codes = decode(trellis, torch.ones(n))
    true = torch.exp(torch.randn(n, generator=g)) * 0.01
    weight = (codes * true + 0.1 * codes.std() * true * torch.randn(k, n, generator=g)).float()
    srow = F.fp16_round(true * (1 + 0.1 * torch.randn(n, generator=g)))
    H = base["H"]
    p = {"weight": weight, "G": H.double() - base["reg"] * torch.eye(k, dtype=torch.float64)}
    new, decoded, accepted = F.refit_row_scales(weight.to(device), trellis.to(device), srow.to(device), H.to(device),
                                                base["reg"], torch.ones(1, n, device=device), decode)
    new, decoded = new.cpu(), decoded.cpu()
    before, after = _fitq_oracle(p, codes, srow), _fitq_oracle(p, codes, new)
    num = (codes.double() * (p["G"] @ weight.double())).sum(0)
    den = (codes.double() * (p["G"] @ codes.double())).sum(0)
    expected = (num / den).half().float()
    changed = new != srow
    assert accepted == int(changed.sum()) > 0 and _is_fp16(new) and bool((new > 0).all())
    assert torch.equal(new[changed], expected[changed])
    assert bool((after[changed] < before[changed]).all()) and torch.equal(after[~changed], before[~changed])
    kept = ~changed & (expected != srow)                    # rounding the minimizer did not help these columns
    assert bool((_fitq_oracle(p, codes, expected)[kept] >= before[kept] * (1 - 1e-9)).all())
    assert torch.equal(decoded, decode(trellis, new))
    again = F.refit_row_scales(weight, trellis, new, H, base["reg"], torch.ones(1, n), decode)
    assert again[2] == 0 and again[1] is None and torch.equal(again[0], new)


@pytest.mark.parametrize("code", [F.T4, F.Q3K2, F.Q3K3, F.Q2K2], ids=lambda code: code.name)
def test_fitq_refit_is_judged_on_the_delivered_outputs(code):
    """With padded outputs a per-column gain can raise the delivered error: such a refit is dropped whole."""
    k, n = 128, 128
    base = _problem(k, n, seed=21)
    G = base["H"].double() - base["reg"] * torch.eye(k, dtype=torch.float64)
    kept = dropped = 0
    for seed in range(24):
        g = torch.Generator().manual_seed(seed)
        trellis, decode = _fitq_tiles(code, k, n, g), _fitq_decoder(code)
        codes = decode(trellis, torch.ones(n))
        srow = F.fp16_round(torch.full((n,), 0.01) * (1 + 0.002 * torch.randn(n, generator=g)))
        weight = (codes * 0.01 + 0.3 * 0.01 * codes.std() * torch.randn(k, n, generator=g)).float()
        sv = torch.ones(1, n)
        sv[:, 1:] = 0                                                       # one delivered output
        new, decoded, accepted = F.refit_row_scales(weight, trellis, srow, base["H"], base["reg"], sv, decode)

        def delivered(scale):
            X = ((weight.double() - codes.double() * scale.double()) @ _rotation(n)) * (sv != 0)
            return float((X * (G @ X)).sum())
        per_column, _, columns = F.refit_row_scales(weight, trellis, srow, base["H"], base["reg"], torch.ones(1, n),
                                                     decode)
        if accepted:
            kept += 1
            assert accepted == columns and torch.equal(new, per_column) and decoded is not None
            assert delivered(new) < delivered(srow)
        else:
            dropped += 1
            assert torch.equal(new, srow) and decoded is None and delivered(per_column) >= delivered(srow)
    assert kept and dropped


def _row_case(n=384, dead=40, seed=3):
    g = torch.Generator().manual_seed(seed)
    base, trellis = _problem(128, n, seed=21), _fitq_tiles(ROW_CODE, 128, n, g)
    codes = ROW_DECODE(trellis, torch.ones(n))
    weight = (codes * 0.01 + 0.2 * 0.01 * codes.std() * torch.randn(128, n, generator=g)).float()
    srow = 0.01 * (1 + 0.1 * torch.randn(n, generator=g))
    sv = torch.ones(1, n)
    sv[:, n - dead:] = 0
    return weight, trellis, srow, base["H"], base["reg"], sv


def test_fitq_refit_does_not_depend_on_the_chunk_size(monkeypatch):
    whole = F.refit_row_scales(*_row_case(), ROW_DECODE)
    seen, rotate = [], Q.blockwise_preapply_had_r_
    monkeypatch.setattr(F, "_REFIT_CHUNK_ELEMENTS", 1)
    monkeypatch.setattr(Q, "blockwise_preapply_had_r_", lambda x, size: (seen.append(x.shape[1]), rotate(x, size))[1])
    chunked = F.refit_row_scales(*_row_case(), ROW_DECODE)
    assert set(seen) == {128} and len(seen) == 6               # two matrices per rotation block, never the whole width
    assert chunked[2] == whole[2] > 0 and torch.equal(chunked[0], whole[0]) and torch.equal(chunked[1], whole[1])


def test_fitq_refit_counts_against_the_serialized_scale():
    """Row scales that are not FP16 yet: the baseline is their cast, so a column whose cast is kept is not accepted."""
    weight, trellis, srow, H, reg, sv = _row_case(dead=0)
    new, _, accepted = F.refit_row_scales(weight, trellis, srow, H, reg, sv, ROW_DECODE)
    assert accepted == int((new != F.fp16_round(srow)).sum())


def test_fitq_refit_out_of_memory_keeps_the_plain_scales(monkeypatch):
    weight, trellis, srow, H, reg, sv = _row_case()

    def fail(*args, **kwargs):
        raise torch.OutOfMemoryError("test")
    monkeypatch.setattr(F, "refit_row_scales", fail)
    args = {"refit_scales": 1, "hessian_regularization_diagonal_addend": reg}
    kept, weight_q, metrics, plain = F._refit_finished(args, weight, weight, trellis, srow, H, sv, decode=ROW_DECODE)
    assert kept is srow and weight_q is weight and plain == {}
    assert metrics == {"iterations": 1, "status": "out_of_memory"}      # the finish step adds its own fields


def test_fitq_finish_returns_the_plain_row_scales_and_their_error():
    weight, trellis, srow, H, reg, sv = _row_case(dead=0)
    weight_q = ROW_DECODE(trellis, srow.half())
    args = {"refit_scales": 1, "hessian_regularization_diagonal_addend": reg}
    kept, refit_q, metrics, plain = F._refit_finished(args, weight, weight_q, trellis, srow, H, sv, decode=ROW_DECODE)
    assert plain == {} and metrics["status"] == "ok" and not torch.equal(kept, srow)
    both_args = dict(args, plain_scales=True)
    _, _, both_metrics, plain = F._refit_finished(both_args, weight, weight_q, trellis, srow, H, sv,
                                                  decode=ROW_DECODE)
    assert both_metrics == metrics and list(plain) == ["plain.fitq_srow"]
    assert plain["plain.fitq_srow"].dtype == torch.float16 and torch.equal(plain["plain.fitq_srow"], srow.half())
    # The error the same finish reports with the option off.
    assert metrics["plain"] == F.finished_error_fields(weight - weight_q, weight, H, args)
    assert metrics["plain"]["hessian_weighted_relative_error"] == F.hessian_error(weight - weight_q, weight, H, reg)[3]
    assert metrics["plain"]["hessian_weighted_relative_error"] > F.hessian_error(weight - refit_q, weight, H, reg)[3]


def _fitq_state(weight, srow_trellis, H, sv, code=ROW_CODE):
    k, n = weight.shape
    return {"weight": weight.clone(), "su": torch.ones(k, 1), "sv": sv, "H": H, "q_fallback": False, "code": code,
            "scales": "matrix", "keep": 64, "k": k, "n": n, "count": 1024}


def test_a_fitq_finish_that_keeps_no_refit_reuses_its_own_error_fields(monkeypatch):
    """Nothing kept: the fields of the package without the refit are the finish step's, computed once."""
    weight, trellis, srow, H, reg, sv = _row_case(dead=0)
    weight_q = ROW_DECODE(trellis, srow.half())
    monkeypatch.setattr(F, "refit_row_scales", lambda *args: (srow, None, 0))
    calls, error = [], F.hessian_error
    monkeypatch.setattr(F, "hessian_error", lambda *args: calls.append(1) or error(*args))
    args = {"refit_scales": 1, "hessian_regularization_diagonal_addend": reg}
    F._fitq_finish(_fitq_state(weight, trellis, H, sv), weight_q.clone(), trellis, srow, args, False)
    off_args = {"hessian_regularization_diagonal_addend": reg}
    F._fitq_finish(_fitq_state(weight, trellis, H, sv), weight_q.clone(), trellis, srow, off_args, False)
    assert len(calls) == 2                                    # one per finish step, none twice
    assert args["error_metrics"]["scale_refit"]["status"] == "no_improvement"
    assert _as_off(args["error_metrics"]) == off_args["error_metrics"]


@pytest.mark.parametrize("table,bits", [(table, bits) for table, codes in FITQ_TABLES.items() for bits in codes])
def test_every_fitq_code_returns_its_plain_row_scales_and_keeps_its_input_scales(table, bits):
    """One FITQ finish step for every code (#796/#797): with plain_scales the encode returns `plain.fitq_srow`, the
    row scales an encode with the option off stores, and nothing else; the refit changes only fitq_srow, so the
    input scales in suh, the trellis and the marker are what the encode without the refit writes."""
    g = torch.Generator().manual_seed(int(10 * bits))
    k, n = 128, 128
    acts = torch.randn(1024, k, generator=g) * torch.logspace(-1, 0.5, k)[torch.randperm(k, generator=g)]
    raw = {"H": acts.T @ acts, "count": 1024}
    weight = torch.randn(k, n, generator=g) * torch.logspace(-1, 0.5, k)[torch.randperm(k, generator=g)][:, None]

    def encode(**options):
        args = {"K": bits, "seed": 787, "sigma_reg": REG, "devices": ["cpu"], "codebook": "fitq", "fitq_keep": 8,
                **options}
        H = {"H": raw["H"].clone(), "count": raw["count"], "finalized": False, "single_use": True}
        _, _, packed = F.quantize_fitq(weight.clone(), H, args, False, codes=FITQ_TABLES[table])
        return packed, args["error_metrics"]
    code = F.code_for_width(bits, FITQ_TABLES[table])
    off, off_metrics = encode()
    both, both_metrics = encode(refit_scales=2, plain_scales=True)
    plain = R.plain_tensors(both)
    stored = {key: value for key, value in both.items() if not key.startswith(R.PLAIN_PREFIX)}
    assert list(plain) == ["fitq_srow"] and plain["fitq_srow"].dtype == torch.float16
    assert stored.keys() == off.keys() and F.validate_fitq_tensors(stored) is code
    assert all(torch.equal(stored[key], off[key]) for key in off if key != "fitq_srow")
    assert not bool((stored["suh"].abs() == 1).all())                   # real input scales, left as encoded
    swapped = stored | plain
    assert all(torch.equal(swapped[key], off[key]) for key in off)
    assert _as_off(both_metrics) == off_metrics
    if code is F.PLAIN8:
        assert both_metrics["scale_refit"]["status"] == "skipped_plain8_refits_in_ldlq"
    else:
        assert both_metrics["scale_refit"]["status"] in ("ok", "no_improvement")


@pytest.mark.parametrize("bits", [2, 4])
def test_fitq_refit_under_strong_input_scales_matches_an_original_basis_oracle(bits):
    """Review #2869: FITQp suh holds input scales with a wide spread. The refit (fitq_srow only) is scored here by an
    independent FP64 oracle in the original basis: the dense reconstruction diag(suh) H Wr H diag(svh) against the
    raw covariance, sharing no code with the refit. The reported error is the oracle's, and the refit lowers it."""
    g = torch.Generator().manual_seed(31 + bits)
    k = n = 128
    gains = torch.logspace(-2, 0.5, k)[torch.randperm(k, generator=g)]          # ~316x input-channel spread
    weight = (torch.randn(k, n, generator=g, dtype=torch.float64) * gains[:, None].double()).float()
    acts = torch.randn(2048, k, generator=g, dtype=torch.float64) @ (
        torch.eye(k, dtype=torch.float64) + 0.3 * torch.randn(k, k, generator=g, dtype=torch.float64) / math.sqrt(k))
    raw = {"H": (acts.T @ acts).float(), "count": 2048}

    def encode(**options):
        args = {"K": bits, "seed": 787, "sigma_reg": REG, "devices": ["cpu"], "codebook": "fitq", "fitq_keep": 16,
                **options}
        H = {"H": raw["H"].clone(), "count": raw["count"], "finalized": False, "single_use": True}
        _, _, packed = F.quantize_fitq(weight.clone(), H, args, False)
        return packed, args["error_metrics"]

    def oracle(packed):
        dense = F.reconstruct_fitq_tensors(packed, dtype=torch.float32).double()
        C, W = raw["H"].double(), weight.double()
        delta = W - dense
        return float(torch.trace(delta.T @ C @ delta) / torch.trace(W.T @ C @ W))
    both, metrics = encode(refit_scales=2, plain_scales=True)
    stored = {key: value for key, value in both.items() if not key.startswith(R.PLAIN_PREFIX)}
    plain = stored | R.plain_tensors(both)
    spread = stored["suh"].float().abs()
    assert float(spread.max() / spread.min()) > 50                              # strongly non-unit suh
    assert metrics["scale_refit"]["status"] == "ok"
    refit_error, plain_error = oracle(stored), oracle(plain)
    assert refit_error < plain_error
    assert metrics["hessian_weighted_relative_error"] == pytest.approx(refit_error, rel=1e-3)
    assert metrics["scale_refit"]["plain"]["hessian_weighted_relative_error"] == pytest.approx(plain_error, rel=1e-3)


@pytest.mark.parametrize("after,su_scale", [(-1e-3, 1.0), (1.7e308, 2.0 ** 8)])
def test_the_trellis_finish_keeps_the_plain_scales_when_a_refit_reports_an_invalid_error(monkeypatch, after,
                                                                                         su_scale):
    """refit.py never keeps such a step; the finish step still does not take a negative or overflowing error."""
    p = _problem(256, 256, seed=9, noise=0.3, su_scale=su_scale)
    off, off_metrics, _ = _finish(p, monkeypatch)
    real = Q.refit_exl3_scales
    monkeypatch.setattr(Q, "refit_exl3_scales", lambda *a, **k: dataclasses.replace(real(*a, **k), error_after=after))
    packed, metrics, _ = _finish(p, monkeypatch, refit_scales=2)
    assert metrics["scale_refit"]["status"] == "rejected_invalid_error"
    assert metrics["scale_refit"]["hessian_weighted_error_fp16_after"] is None or after < 0
    assert all(torch.equal(packed[key], off[key]) for key in off)
    assert _as_off(metrics) == off_metrics == {key: value for key, value in metrics.items() if key != "scale_refit"}


@pytest.mark.parametrize("negative,accepted", [(True, 0), (False, 128)])
def test_fitq_refit_never_takes_a_step_below_zero(negative, accepted):
    """Every column: code c = e1, scale 1, weight 2 e1 + e2, so the step to scale 2 lowers the column error by 1.
    With G = diag(1, -0.5, 1, ...) the error would go from 0.5 to -0.5, which is round-off of an indefinite G, not a
    fit; with G = diag(1, 0.5, 1, ...) it goes from 1.5 to 0.5 and is taken."""
    k = n = 128
    codes = torch.zeros(k, n)
    codes[0] = 1.0
    weight = codes * 2.0
    weight[1] = 1.0
    G = torch.ones(k)
    G[1] = -0.5 if negative else 0.5
    reg = 0.25
    H = torch.diag(G + reg)
    new, decoded, kept = F.refit_row_scales(weight, None, torch.ones(n), H, reg, torch.ones(1, n),
                                            decode=lambda trellis, srow: codes * srow.float())
    assert kept == accepted and (decoded is None) == (not accepted)
    if accepted:
        assert bool((new == 2.0).all())


# ------------------------------------------------------------------------------------------ shipped quantizers
def _projection(seed=0, outputs=256, inputs=256, rows=2048):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(rows, inputs, generator=g) @ (torch.eye(inputs) + 0.4 * torch.randn(inputs, inputs, generator=g)
                                                  / math.sqrt(inputs))
    X *= torch.exp(0.5 * torch.randn(inputs, generator=g))
    weight = torch.randn(outputs, inputs, generator=g) * torch.exp(0.4 * torch.randn(outputs, 1, generator=g)) / 8
    return weight.to(torch.bfloat16).cuda(), {"H": (X.T @ X).float().cuda(), "count": rows, "finalized": False}


def _quantize(weight, raw, codebook, bits, table="fitqp", **options):
    """One matrix through quantize_exl3 (every codebook, the markerless 3INST included), or for a FITQ table other
    than the codebook's own through fitq.quantize_fitq(codes=...): (packed, metrics)."""
    args = {"K": bits, "seed": 787, "sigma_reg": REG, "devices": [torch.device("cuda:0")], "codebook": codebook,
            "apply_out_scales": None, **options}
    H_data = {"H": raw["H"].clone(), "count": raw["count"], "finalized": False, "single_use": True}
    if table == "fitqp":
        _, _, packed = Q.quantize_exl3(weight.T.float().contiguous(), H_data, args, return_weight_q=False)
    else:
        _, _, packed = F.quantize_fitq(weight.T.float().contiguous(), H_data, args, False, codes=FITQ_TABLES[table])
    return {key: value.cpu() for key, value in packed.items()}, args["error_metrics"]


def _decode(packed, codebook):
    """Packed tensors [in, out] in FP64: the native code values, then the oracle's own rotations and scales.
    ``reconstruct_exl3_tensors`` instead rounds to FP16 after each rotation and scale (about 1.6e-7 relative error)."""
    trellis = packed["trellis"].cuda().contiguous()
    if "fitq_srow" in packed:                              # the marker names the code
        codes = _fitq_decoder(F.CODES_BY_ID[int(packed["fitq"])])(trellis, packed["fitq_srow"].cuda())
    else:
        codes = torch.empty(packed["suh"].numel(), packed["svh"].numel(), dtype=torch.float16, device="cuda")
        Q.ext.reconstruct(codes, trellis, trellis.shape[-1] // 16, codebook == "mcg", codebook == "mul1")
    left, right = (_rotation(size).cuda() for size in codes.shape)
    return packed["suh"].cuda().double()[:, None] * (left @ codes.double() @ right) * packed["svh"].cuda().double()


def _relative_error(restored, weight, raw):
    """Undamped relative error of a dense [in, out] reconstruction under the raw covariance, in FP64."""
    w, H = weight.double(), raw["H"].double() / raw["count"]
    delta = w - restored.T.double()
    return float(((delta @ H) * delta).sum() / ((w @ H) * w).sum())


@cuda
@pytest.mark.parametrize("codebook,bits,table", [(book, bits, "fitqp") for book, bits in CASES] + FITQ_PACKAGES
                         + [("fitq", 8, "fitqp")])
def test_zero_is_byte_identical_and_refit_lowers_the_packed_error(codebook, bits, table):
    weight, raw = _projection(int(10 * bits))
    default, metrics = _quantize(weight, raw, codebook, bits, table)
    zero, zero_metrics = _quantize(weight, raw, codebook, bits, table, refit_scales=0)
    assert metrics == zero_metrics and "scale_refit" not in metrics
    assert default.keys() == zero.keys() and all(torch.equal(default[key], zero[key]) for key in default)

    packed, refit = _quantize(weight, raw, codebook, bits, table, refit_scales=3)
    assert packed.keys() == default.keys()
    assert all(packed[key].dtype == default[key].dtype and packed[key].shape == default[key].shape for key in packed)
    scales = {"fitq_srow"} if "fitq_srow" in packed else {"suh", "svh"}
    assert all(torch.equal(packed[key], default[key]) for key in packed if key not in scales)
    if codebook == "fitq" and bits == 8:
        assert refit["scale_refit"]["status"] == "skipped_plain8_refits_in_ldlq"
        assert torch.equal(packed["fitq_srow"], default["fitq_srow"])
        return
    assert refit["scale_refit"]["status"] == "ok"
    before, after = (_relative_error(_decode(x, codebook), weight, raw) for x in (default, packed))
    assert after < before
    assert refit["hessian_weighted_relative_error"] == pytest.approx(after, rel=1e-3)
    # The gain survives the FP16 arithmetic of the shipped reference decode.
    replay = [_relative_error(Q.reconstruct_exl3_tensors(x, device="cuda:0"), weight, raw) for x in (default, packed)]
    assert replay[1] < replay[0]
    if "fitq_srow" in packed:
        # The refit changes only fitq_srow: the input scales in suh stay what the encode stored.
        assert F.validate_fitq_tensors(packed) is F.code_for_width(bits, FITQ_TABLES[table])
        assert torch.equal(packed["suh"], default["suh"]) and not bool((packed["suh"].abs() == 1).all())
        assert bool((packed["svh"].abs() == 1).all())


@cuda
@pytest.mark.parametrize("codebook,bits", [("mcg", 4), ("mul1", 4), ("fitq", 4), ("fitq", 3), ("fitq", 2.5),
                                           ("fitq", 2), ("mul1", 2)])
def test_batched_refit_equals_one_matrix_at_a_time(codebook, bits):
    items = [_projection(seed) for seed in range(3)]
    batched = glm5_core.quantize_projections(items, bits=bits, codebook=codebook, refit_scales=2)
    for (weight, raw), (packed, metrics, _) in zip(items, batched):
        alone, alone_metrics, _ = glm5_core.quantize_projection(weight, raw, bits=bits, codebook=codebook,
                                                                refit_scales=2)
        assert all(torch.equal(packed[key], alone[key]) for key in alone) and metrics == alone_metrics


@cuda
@pytest.mark.parametrize("codebook,bits", [("mcg", 4), ("mul1", 4), ("3inst", 4), ("fitq", 4), ("fitq", 2),
                                           ("fitq", 3), ("mul1", 2)])
def test_refit_never_raises_the_error_of_a_padded_matrix(codebook, bits):
    weight, raw = _projection(11, outputs=200)
    padded = torch.zeros(256, 256, dtype=weight.dtype, device="cuda")
    padded[:200] = weight
    plain, refit = (_quantize(padded, raw, codebook, bits, refit_scales=n)[0] for n in (0, 3))
    before, after = (_relative_error(_decode(x, codebook)[:, :200], weight, raw) for x in (plain, refit))
    assert after <= before and torch.equal(refit["trellis"], plain["trellis"])
    assert bool((refit["svh"][200:] == 0).all())


@cuda
@pytest.mark.parametrize("bits", [3, 4])
def test_one_encode_yields_both_packages_for_the_markerless_3inst(bits):
    """3INST has no marker, so it is reached through quantize_exl3 rather than the glm5_core entry points."""
    weight, raw = _projection(int(5 * bits))
    off, off_metrics = _quantize(weight, raw, "3inst", bits)
    refit, refit_metrics = _quantize(weight, raw, "3inst", bits, refit_scales=3)
    both, both_metrics = _quantize(weight, raw, "3inst", bits, refit_scales=3, plain_scales=True)
    stored = {key: value for key, value in both.items() if not key.startswith(R.PLAIN_PREFIX)}
    assert both_metrics == refit_metrics and _as_off(refit_metrics) == off_metrics
    assert stored.keys() == refit.keys() and all(torch.equal(stored[key], refit[key]) for key in refit)
    swapped = stored | R.plain_tensors(both)
    assert set(R.plain_tensors(both)) == {"suh", "svh"} and swapped.keys() == off.keys()
    assert all(torch.equal(swapped[key], off[key]) for key in off)
    assert any(not torch.equal(stored[key], off[key]) for key in ("suh", "svh"))


@cuda
@pytest.mark.parametrize("codebook,bits", [("mcg", 4), ("mul1", 2), ("mul1", 4)]
                         + [("fitq", bits) for bits in (2, 2.5, 3, 4, 6, 8)])
def test_one_encode_yields_both_packages(codebook, bits):
    """plain_scales: the packed result is the refit package, and with the plain scales swapped in it is,
    byte for byte and with the same error, what an encode with the option off returns."""
    weight, raw = _projection(int(7 * bits))
    off, off_metrics, off_evidence = glm5_core.quantize_projection(weight, raw, bits=bits, codebook=codebook)
    refit, refit_metrics, _ = glm5_core.quantize_projection(weight, raw, bits=bits, codebook=codebook, refit_scales=3)
    both, both_metrics, evidence = glm5_core.quantize_projection(weight, raw, bits=bits, codebook=codebook,
                                                                 refit_scales=3, plain_scales=True)
    plain = R.plain_tensors(both)
    stored = {key: value for key, value in both.items() if not key.startswith(R.PLAIN_PREFIX)}
    assert both_metrics == refit_metrics and evidence == off_evidence
    assert stored.keys() == refit.keys() and all(torch.equal(stored[key], refit[key]) for key in refit)
    assert set(plain) == ({"fitq_srow"} if "fitq_srow" in off else {"suh", "svh"})
    swapped = stored | plain
    assert swapped.keys() == off.keys() and all(torch.equal(swapped[key], off[key]) for key in off)
    assert _as_off(refit_metrics) == off_metrics
    if not (codebook == "fitq" and bits == 8):
        assert any(not torch.equal(stored[key], off[key]) for key in plain)
    batched = glm5_core.quantize_projections([(weight, raw)] * 2, bits=bits, codebook=codebook, refit_scales=3,
                                             plain_scales=True)
    for packed, metrics, _ in batched:
        assert packed.keys() == both.keys() and all(torch.equal(packed[key], both[key]) for key in both)
        assert metrics == both_metrics


@cuda
def test_the_returned_weight_is_the_packed_reconstruction_after_a_refit():
    weight, raw = _projection(5)
    args = {"K": 3, "seed": 787, "sigma_reg": .025, "devices": [torch.device("cuda:0")], "codebook": "mcg",
            "apply_out_scales": None, "refit_scales": 2}
    H_data = {"H": raw["H"].clone(), "count": raw["count"], "finalized": False}
    returned, _, packed = Q.quantize_exl3(weight.T.float().contiguous(), H_data, args, return_weight_q=True)
    torch.testing.assert_close(returned.double(), _decode(packed, "mcg"), rtol=1e-6, atol=1e-6)


@cuda
def test_refit_out_of_memory_keeps_the_plain_scales(monkeypatch):
    weight, raw = _projection(6)
    plain, plain_metrics, _ = glm5_core.quantize_projection(weight, raw, bits=4, codebook="mcg")

    def fail(*args, **kwargs):
        raise torch.OutOfMemoryError("test")
    monkeypatch.setattr(Q, "refit_exl3_scales", fail)
    packed, metrics, _ = glm5_core.quantize_projection(weight, raw, bits=4, codebook="mcg", refit_scales=2)
    assert {key: metrics["scale_refit"][key] for key in ("iterations", "status")} == {"iterations": 2,
                                                                                      "status": "out_of_memory"}
    assert _as_off(metrics) == plain_metrics == {key: value for key, value in metrics.items() if key != "scale_refit"}
    assert all(torch.equal(packed[key], plain[key]) for key in plain)
