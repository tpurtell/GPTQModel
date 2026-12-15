# SPDX-License-Identifier: Apache-2.0
"""FITQ rotation widths (#843): each matrix states its input and output Hadamard block widths, the sign records carry
them (``suh`` [in / R_in, R_in], ``svh`` [out / R_out, R_out]), and nothing assumes 128.

- An R-wide rotation (the H128 rotation of each 128 slice, then the cross-slice mix) is the dense Sylvester H_R block,
  and at R = 128 it is the classic arithmetic, byte for byte.
- The Hessian congruence, one matrix and batched, is H_R (D H D + reg I) H_R.
- A wide encode decodes back through the reference decoder: the decoder's rotation inverts the encoder's (codes taken
  as the rotated weight itself), and a real encode reproduces its reported error and its returned weight.
- The int8 held-out score keeps 128-wide INT8 blocks after an R-wide input rotation (row-by-row FP64 oracle).
- A tensor set or storage record without the widths, or with widths that disagree, is refused; the classic codebooks
  take no rotation.
"""
import math

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F
from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as Q
from gptqmodel.exllamav3.util.hadamard import get_hadamard_dt


def sylvester(n, dtype=torch.float64):
    h = torch.ones(1, 1, dtype=dtype)
    while len(h) < n:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return h / math.sqrt(n)


def blocks(width, block):
    return torch.block_diag(*[sylvester(block)] * (width // block))


@pytest.mark.parametrize("rotation", [128, 256, 512, 2048])
def test_a_wide_rotation_is_the_dense_sylvester_block(rotation):
    g = torch.Generator().manual_seed(rotation)
    left = torch.randn(2 * rotation, 96, generator=g, dtype=torch.float64)
    right = torch.randn(24, 2 * rotation, generator=g, dtype=torch.float64)
    want_l, want_r = blocks(2 * rotation, rotation) @ left, right @ blocks(2 * rotation, rotation)
    got_l, got_r = left.clone(), right.clone()
    Q.blockwise_preapply_had_l_(got_l, rotation)
    Q.blockwise_preapply_had_r_(got_r, rotation)
    torch.testing.assert_close(got_l, want_l, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(got_r, want_r, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(Q.preapply_had_l(left.float(), rotation).double(), want_l, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(Q.preapply_had_r(right.float(), rotation).double(), want_r, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_128_rotation_is_the_classic_arithmetic_byte_for_byte(dtype):
    """The pre-#843 code, verbatim: one H128 product per 128 block."""
    g = torch.Generator().manual_seed(843)
    x = torch.randn(384, 256, generator=g).to(dtype)
    had = get_hadamard_dt(128, x.device, dtype, 1 / math.sqrt(128))
    classic_l = (had @ x.view(-1, 128, 256)).view(384, 256)
    classic_r = (x.view(384, -1, 128) @ had).view(384, 256)
    got_l, got_r = x.clone(), x.clone()
    Q.blockwise_preapply_had_l_(got_l, 128)
    Q.blockwise_preapply_had_r_(got_r, 128)
    assert torch.equal(got_l, classic_l) and torch.equal(got_r, classic_r)
    if dtype == torch.float32:
        assert torch.equal(Q.preapply_had_l(x, 128), classic_l) and torch.equal(Q.preapply_had_r(x, 128), classic_r)


@pytest.mark.parametrize("width,rotation", [(256, 64), (256, 192), (256, 512), (384, 256), (256, True)])
def test_a_rotation_block_is_a_power_of_two_of_at_least_128_dividing_the_width(width, rotation):
    with pytest.raises(ValueError, match="rotation block"):
        Q.blockwise_preapply_had_l_(torch.zeros(width, 128, dtype=torch.float64), rotation)
    with pytest.raises(ValueError, match="rotation block"):
        Q.rotation_of({"rotation": (rotation, 128)}, width, 128)


def _covariance(k, seed=1, rows=2048):
    g = torch.Generator().manual_seed(seed)
    acts = torch.randn(rows, k, generator=g) @ (torch.eye(k) + 0.2 * torch.randn(k, k, generator=g))
    return acts.T @ acts / rows


@pytest.mark.parametrize("rotation", [128, 512])
def test_the_hessian_congruence_takes_the_input_rotation(rotation):
    k = 1024
    H = _covariance(k)
    su = torch.where(torch.rand(k, 1, generator=torch.Generator().manual_seed(2)) < 0.5, -1.0, 1.0)
    args = {"rotation": (rotation, 128), "sigma_reg": 0.025}
    got = H.clone()
    Q.regularize_and_transform_hessian_(got, su=su, diag_mean=H.diagonal().mean(), quant_args=args)
    B = blocks(k, rotation)
    D = su.double().flatten()
    want = H.double() * D[:, None] * D[None, :]
    want.diagonal().add_(0.025 * float(H.diagonal().mean()))
    want = B @ want @ B
    torch.testing.assert_close(got.double(), want, rtol=2e-6, atol=2e-6 * float(want.abs().max()))
    # The batched private congruence is the one-matrix congruence.
    batched, _ = Q._batch_congruence([{"H": H}, {"H": H}], [su, su], [dict(args), dict(args)])
    torch.testing.assert_close(batched[0], got, rtol=1e-6, atol=1e-6 * float(got.abs().max()))
    assert torch.equal(batched[0], batched[1])
    with pytest.raises(ValueError, match="one input rotation"):
        Q._batch_congruence([{"H": H}, {"H": H}], [su, su], [dict(args), {"rotation": (2 * rotation, 128)}])


def _args(rotation, K=4, **extra):
    return {"K": K, "seed": 787, "sigma_reg": 0.025, "devices": ["cpu"], "codebook": "fitq", "rotation": rotation,
            "fitq_keep": 8, **extra}


def _capture(k, seed=5):
    return {"H": _covariance(k, seed) * 2048, "count": 2048, "finalized": False, "single_use": True}


def _weight(k, n, seed=6):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(k, n, generator=g) * (0.02 + 0.03 * torch.rand(1, n, generator=g))


ROTATIONS = [(128, 128), (512, 128), (256, 256), (512, 512)]


@pytest.mark.parametrize("rotation", ROTATIONS)
@pytest.mark.parametrize("scales", [False, True])
def test_the_reference_decoder_inverts_the_encoder_rotation(monkeypatch, rotation, scales):
    """Codes equal to the rotated weight decode to the weight: the decoder's sign records and rotations undo the
    encoder's exactly, at any widths."""
    k, n = 512, 512
    weight = _weight(k, n)
    state = F._fitq_prepare(weight.clone(), _capture(k), _args(rotation, fitq_input_scales=scales), F.T4,
                            defer_factor=True)
    rotated, su, sv = state["weight"], state["su"], state["sv"]
    tensors = {"trellis": torch.zeros(k // 16, n // 16, F.T4.tile_width, dtype=torch.int16),
               "suh": su.reshape(k // rotation[0], rotation[0]).half(), "svh": sv.reshape(n // rotation[1], rotation[1]).half(),
               "fitq": torch.tensor(F.T4.code_id, dtype=torch.int32), "fitq_srow": torch.ones(n, dtype=torch.float16)}
    assert torch.equal(tensors["suh"].float().flatten(), su.flatten())     # the stored suh is exactly the encoder's
    monkeypatch.setattr(F, "reconstruct_rotated", lambda trellis, srow, code: rotated.clone())
    torch.testing.assert_close(F.reconstruct_fitq_tensors(tensors), weight, rtol=1e-5, atol=2e-7)


@pytest.mark.parametrize("rotation", ROTATIONS)
@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_a_wide_encode_round_trips_through_the_reference_decoder(rotation, bits):
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors

    k, n = 512, 512
    weight = _weight(k, n)
    capture = _capture(k)
    H = (capture["H"] / capture["count"]).double()
    args = _args(rotation, K=bits)
    weight_q, _, packed = F.quantize_fitq(weight.clone(), capture, args, True)
    assert packed["suh"].shape == (k // rotation[0], rotation[0])
    assert packed["svh"].shape == (n // rotation[1], rotation[1])
    assert F.fitq_rotation(packed) == rotation and args["error_metrics"]["rotation"] == list(rotation)
    decoded = reconstruct_exl3_tensors(packed, device="cpu")
    torch.testing.assert_close(decoded, weight_q, rtol=1e-4, atol=1e-6)
    dW = (decoded.double() - weight.double()).T
    rel = float(((dW @ H) * dW).sum() / ((weight.double().T @ H) * weight.double().T).sum())
    assert rel == pytest.approx(args["error_metrics"]["hessian_weighted_relative_error"], rel=2e-2)
    assert rel < {2: 0.2, 3: 6e-2, 4: 3e-2, 6: 3e-3, 8: 1e-3}[bits]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("inputs", [512, 2048, 4096])
@pytest.mark.parametrize("bits,code", [(2, F.Q3K2), (3, F.Q3K3), (4, F.T4), (6, F.Q4K6), (6, F.T6), (8, F.PLAIN8)],
                         ids=lambda value: getattr(value, "name", None))
@pytest.mark.parametrize("outputs", [200, 256])
def test_cuda_whole_width_input_rotation_encodes_stores_and_decodes(inputs, bits, code, outputs):
    """The projection API at the code's own beam with the input rotated over its whole width: the stored tensors decode
    to ``diag(suh) H_in Wr H_out diag(svh)`` with dense FP64 rotations, with the error the quantizer reports. That
    error counts every stored column: 200 outputs are stored as 256, and the 56 padding columns miss their zero target
    until ``svh`` drops them."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors
    from gptqmodel.utils import glm5_core

    stored, rotation = 256, (inputs, 128)
    native = _weight(outputs, inputs, seed=31)
    H = _covariance(inputs, seed=32, rows=2 * inputs)
    raw = {"H": (H * 2 * inputs).cuda(), "count": 2 * inputs, "finalized": False}
    if code is F.T6:
        working = torch.zeros(inputs, stored)
        working[:, :outputs] = native.T
        args = {"K": 6, "seed": 787, "sigma_reg": 0.025, "devices": [torch.device("cuda:0")], "codebook": "fitq",
                "rotation": rotation}
        _, _, packed = F.quantize_fitq(working.cuda(), dict(raw, single_use=True), args, False, codes=F.T6_CODES)
        packed, metrics = {key: value.cpu() for key, value in packed.items()}, args["error_metrics"]
    else:
        options = dict(bits=bits, device="cuda:0", codebook="fitq", rotation=rotation)
        packed, metrics, _ = glm5_core.quantize_projection(native.cuda(), raw, **options)
        for batched, *_ in glm5_core.quantize_projections([(native.cuda(), raw)] * 2, **options):
            assert all(torch.equal(batched[key], value) for key, value in packed.items())
    assert F.validate_fitq_tensors(packed, rotation=rotation) is code and int(packed["fitq"]) == code.code_id
    assert packed["suh"].shape == (1, inputs) and bool((packed["suh"].abs() == 1).all())
    wr = F.reconstruct_rotated(packed["trellis"], packed["fitq_srow"], code).double()
    want = blocks(inputs, inputs) @ wr @ blocks(stored, 128)
    want = want * packed["suh"].double().reshape(-1, 1)
    svh = packed["svh"].double().reshape(-1)
    assert bool((svh[:outputs].abs() == 1).all()) and bool((svh[outputs:] == 0).all())
    decoded = reconstruct_exl3_tensors(packed, device="cuda:0").cpu().double()
    torch.testing.assert_close(decoded, want * svh, rtol=0, atol=2e-6)

    def weighted(rows):
        return float(((rows @ H.double()) * rows).sum())

    delivered = weighted((want * svh)[:, :outputs].T - native.double())
    padding = weighted(want[:, outputs:].T)                # a sign per column would not change it
    assert (padding > 0.1 * delivered) if outputs < stored else padding == 0
    rel = (delivered + padding) / weighted(native.double())
    assert rel == pytest.approx(metrics["hessian_weighted_relative_error"], rel=2e-2)
    assert rel < {2: 0.15, 3: 4e-2, 4: 2e-2, 6: 2e-3, 8: 5e-4}[bits]


def test_the_width_changes_the_codes_not_the_sign_streams():
    """The codes see the rotated weight, so the stored trellis differs between widths; the sign streams (the seeded
    generator's order) do not."""
    k, n = 512, 256
    weight = _weight(k, n)
    _, _, narrow = F.quantize_fitq(weight.clone(), _capture(k), _args((128, 128)), False)
    _, _, wide = F.quantize_fitq(weight.clone(), _capture(k), _args((512, 128)), False)
    assert torch.equal(narrow["suh"].flatten(), wide["suh"].flatten())
    assert torch.equal(narrow["svh"], wide["svh"])
    assert not torch.equal(narrow["trellis"], wide["trellis"])


@pytest.mark.parametrize("rotation", [(512, 128), (256, 256)])
@pytest.mark.parametrize("scales", [False, True])
def test_held_out_int8_keeps_128_blocks_after_a_wide_rotation(rotation, scales):
    """Exact and int8 error on held-out rows against an FP64 oracle that rotates one row by the dense H_R_in blocks,
    quantizes each 128 slice of the rotated row to INT8, and rotates the output by H_R_out. Padded outputs crop."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors

    inputs, outputs, stored = 512, 200, 256
    native = _weight(outputs, inputs, seed=11)                      # native [out, in]
    working = torch.zeros(inputs, stored)
    working[:, :outputs] = native.T
    _, _, packed = F.quantize_fitq(working, _capture(inputs, seed=12), _args(rotation, fitq_input_scales=scales), False)
    rows = (torch.randn(7, inputs, generator=torch.Generator().manual_seed(3)) * torch.logspace(-1, 1, inputs)).bfloat16()
    exact, int8 = F.held_out_errors(native, packed, rows)

    wr = F.reconstruct_rotated(packed["trellis"], packed["fitq_srow"], F.code_for_width(4)).double()
    dense = reconstruct_exl3_tensors(packed, device="cpu").double()
    suh, svh = packed["suh"].double().flatten(), packed["svh"].double().flatten()
    rot_in, rot_out = blocks(inputs, rotation[0]), blocks(stored, rotation[1])
    num = num8 = den = 0.0
    for row in rows.double():
        want = native.double() @ row
        v = rot_in @ (row * suh)
        q = torch.cat([torch.round(part / (part.abs().max() / 127)) * (part.abs().max() / 127) for part in v.split(128)])
        got = (rot_out @ (q @ wr)) * svh
        num += float(((row @ dense)[:outputs] - want).square().sum())
        num8 += float((got[:outputs] - want).square().sum())
        den += float(want.square().sum())
    assert exact == pytest.approx(num / den, rel=1e-2)
    assert int8 == pytest.approx(num8 / den, rel=1e-2)


def test_the_torch_linear_decodes_a_wide_rotation():
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors

    k, n = 256, 1024                                    # an output block wider than one 32-tile forward chunk
    weight = _weight(k, n, seed=21)
    _, _, packed = F.quantize_fitq(weight.clone(), _capture(k, seed=22), _args((256, 1024), K=8), False)
    layer = ExllamaV3TorchLinear.from_tensors(in_features=k, out_features=n, name="p", tensors=packed)
    entry = layer.tensor_storage_entry()
    assert entry["rotation"] == {"input": 256, "output": 1024}
    assert entry["stored_tensors"]["p.suh"]["shape"] == [1, 256]
    ref = reconstruct_exl3_tensors(packed, device="cpu")
    torch.testing.assert_close(layer.get_weight_tensor(torch.float32), ref, rtol=0, atol=1e-6)
    x = torch.randn(3, k, generator=torch.Generator().manual_seed(23))
    torch.testing.assert_close(layer(x).float(), x @ ref, rtol=2e-3, atol=2e-3)
    # The storage record states the widths: a record that disagrees with the sign records is refused.
    shell = ExllamaV3TorchLinear(in_features=k, out_features=n, name="p",
                                 tensor_storage=dict(entry, rotation={"input": 128, "output": 1024}), tensors=packed)
    with pytest.raises(ValueError, match="disagrees with the matrix record"):
        shell.get_weight_tensor(torch.float32)


# ----------------------------------------------------------------------------------------------- refusals
def _packed(rotation=(256, 128)):
    _, _, packed = F.quantize_fitq(_weight(256, 128).clone(), _capture(256), _args(rotation, K=8), False)
    return packed


def test_the_encoder_needs_the_rotation_stated():
    args = _args((128, 128))
    del args["rotation"]
    with pytest.raises(ValueError, match="states each matrix's rotation"):
        F.quantize_fitq(_weight(256, 128), _capture(256), args, False)
    for bad in ((64, 128), (256, 384), (512, 128), (256,), 256):
        with pytest.raises(ValueError, match="rotation"):
            F.quantize_fitq(_weight(256, 128), _capture(256), _args(bad), False)


@pytest.mark.parametrize("case", ["suh flat", "svh flat", "suh block 64"])
def test_a_tensor_set_without_its_widths_is_refused(case):
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors
    from gptqmodel.utils.kimi_k3_core_format import validate_core_tensors

    packed = _packed()
    key = case.split()[0]
    packed[key] = packed[key].flatten() if case.endswith("flat") else packed[key].reshape(-1, 64)
    for check in (F.validate_fitq_tensors, F.reconstruct_fitq_tensors, lambda t: reconstruct_exl3_tensors(t, device="cpu"),
                  lambda t: validate_core_tensors(t, [128, 256], codebook="fitq")):
        with pytest.raises(ValueError):
            check(packed)


def test_the_matrix_record_and_the_sign_records_must_agree():
    packed = _packed((256, 128))
    assert F.validate_fitq_tensors(packed, rotation=(256, 128)) is F.PLAIN8
    for wrong in ((128, 128), (256, 256)):
        with pytest.raises(ValueError, match="disagrees with the matrix record"):
            F.validate_fitq_tensors(packed, rotation=wrong)


def test_a_storage_record_without_the_rotation_is_refused():
    assert F.storage_rotation(None) is None and F.storage_rotation({}) is None
    assert F.storage_rotation({"rotation": F.rotation_record((256, 128))}) == (256, 128)
    with pytest.raises(ValueError, match="FITQ format 1 .* is not read here"):
        F.storage_rotation({"codebook": "fitq_t4"})
    for entry in ({"rotation": None}, {"rotation": {"input": 256}}, {"rotation": {"input": 256, "output": 128.0}},
                  {"rotation": [256, 128]}, {"rotation": {"input": 256, "output": 128, "block": 128}}):
        with pytest.raises(ValueError, match="states its rotation"):
            F.storage_rotation(entry)


def test_the_torch_linear_refuses_a_record_without_the_rotation():
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear

    packed = _packed()
    entry = ExllamaV3TorchLinear.from_tensors(in_features=256, out_features=128, name="p", tensors=packed).tensor_storage_entry()
    del entry["rotation"]
    layer = ExllamaV3TorchLinear(in_features=256, out_features=128, name="p", tensor_storage=entry, tensors=packed)
    with pytest.raises(ValueError, match="FITQ format 1 .* is not read here"):
        layer.get_weight_tensor(torch.float32)


def test_format_1_tensors_are_refused_by_name():
    """Both sign records flat is the layout of FITQ 1.0: every decoder says so instead of naming a geometry error."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors
    from gptqmodel.utils.kimi_k3_core_format import validate_core_tensors

    packed = _packed()
    packed.update(suh=packed["suh"].flatten(), svh=packed["svh"].flatten())
    for check in (F.validate_fitq_tensors, F.reconstruct_fitq_tensors, lambda t: reconstruct_exl3_tensors(t, device="cpu"),
                  lambda t: validate_core_tensors(t, [128, 256], codebook="fitq")):
        with pytest.raises(ValueError, match="FITQ format 1 .* is not read here"):
            check(packed)


def test_the_projection_api_needs_the_rotation_for_fitq_only():
    from gptqmodel.utils import glm5_core

    weight, raw = torch.randn(128, 256), {"H": torch.eye(256), "count": 8, "finalized": False}

    def stage(codebook, **options):
        return glm5_core._projection_inputs(weight, raw, bits=4, seed=1, sigma=.025, device="cpu", codebook=codebook,
                                            apply_out_scales=None, fitq_keep=None, **options)[2]
    assert stage("fitq", rotation=(256, 128))["rotation"] == (256, 128)
    with pytest.raises(ValueError, match="needs the"):
        stage("fitq")
    with pytest.raises(ValueError, match="rotation block"):
        stage("fitq", rotation=(512, 128))
    for classic in ("mcg", "mul1"):
        assert "rotation" not in stage(classic)
        with pytest.raises(ValueError, match="takes no rotation"):
            stage(classic, rotation=(128, 128))


def test_the_classic_body_takes_no_rotation():
    args = {"K": 4, "seed": 787, "sigma_reg": 0.025, "devices": ["cpu"], "codebook": "mcg", "rotation": (128, 128),
            "apply_out_scales": None}
    with pytest.raises(ValueError, match="takes no rotation argument"):
        Q._rotate_trellis(_weight(256, 128), _capture(256), args, None, verbose=False, swap_to_device=None)


def test_a_hessian_finalized_for_one_rotation_is_not_reused_for_another():
    capture = _capture(512)
    capture.pop("single_use")
    first = _args((512, 128))
    Q.finalize_capture_H(capture, first, False)
    assert capture["rotation"] == 512
    Q.finalize_capture_H(capture, _args((512, 128)), False)
    with pytest.raises(ValueError, match="finalized for a 512-wide input rotation"):
        Q.finalize_capture_H(capture, _args((128, 128)), False)
