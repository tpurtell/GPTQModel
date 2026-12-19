# SPDX-License-Identifier: Apache-2.0
"""Batched FITQ encode (quantize_fitq_many / quantize_projections): bit-identical to one matrix at a time."""

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F
from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as Q
from gptqmodel.utils import glm5_core

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _raw(inputs, seed, rows=None):
    g = torch.Generator().manual_seed(seed)
    rows = rows or 4 * inputs
    X = torch.randn(rows, inputs, generator=g) * (1 + torch.rand(inputs, generator=g))
    return {"H": (X.T @ X).float().cuda(), "count": rows, "finalized": False}


def _weight(outputs, inputs, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(outputs, inputs, generator=g) / 8).to(torch.bfloat16).cuda()


def _same(a, b):
    packed_a, metrics_a, evidence_a = a
    packed_b, metrics_b, evidence_b = b
    assert packed_a.keys() == packed_b.keys()
    for key in packed_a:
        assert packed_a[key].dtype == packed_b[key].dtype and torch.equal(packed_a[key], packed_b[key]), key
    assert metrics_a == metrics_b and evidence_a == evidence_b


@pytest.mark.parametrize("bits", [2, 2.5, 3.5, 4, 4.5, 5, 5.5, 6, 8])
def test_quantize_projections_matches_one_by_one(bits):
    # Gate/up-like pairs share one Hessian, plus a second geometry in the same call (its own lockstep batch).
    items = []
    for expert in range(3):
        raw = _raw(256, 100 + expert)
        items += [(_weight(384, 256, 10 * expert), raw), (_weight(384, 256, 10 * expert + 1), raw)]
    items.append((_weight(256, 384, 77), _raw(384, 78)))
    items.append((_weight(256, 384, 79), _raw(384, 80)))
    alone = [glm5_core.quantize_projection(w, r, bits=bits, device="cuda:0", codebook="fitq", rotation=(128, 128)) for w, r in items]
    batched = glm5_core.quantize_projections(items, bits=bits, device="cuda:0", codebook="fitq", rotation=(128, 128))
    assert len(batched) == len(alone)
    for a, b in zip(alone, batched):
        _same(a, b)


def test_mixed_widths_and_plain8_in_one_call_match_quantize_fitq():
    def entries():
        out = []
        for index, bits in enumerate((4, 4, 6, 8, 4, 6, 2, 3, 2, 2.5)):
            weight = torch.zeros((256, 384), dtype=torch.float32, device="cuda")
            weight[:, :320].copy_(_weight(320, 256, 200 + index).float().T)
            raw = _raw(256, 300 + index)
            raw["single_use"] = True
            out.append((weight, raw, {"K": bits, "seed": 787, "sigma_reg": .025, "devices": [torch.device("cuda:0")],
                                      "codebook": "fitq", "rotation": (128, 128)}))
        return out
    alone = []
    for weight, raw, args in entries():
        _, err, packed = F.quantize_fitq(weight, raw, args)
        alone.append((err, packed, args["error_metrics"]))
    many_entries = entries()
    many_args = [args for _, _, args in many_entries]
    many = F.quantize_fitq_many(many_entries)
    assert many_entries == [None] * len(many_args)          # the batch takes each entry from the caller's list
    for (err, packed, metrics), (_, err_b, packed_b), args in zip(alone, many, many_args):
        assert err == err_b and metrics == args["error_metrics"]
        assert packed.keys() == packed_b.keys() and all(torch.equal(packed[k], packed_b[k]) for k in packed)


def test_batch_ldlq_matches_per_matrix_and_hands_unsettled_tiles_back():
    code = F.FITQP_CODES[4]
    g = torch.Generator().manual_seed(20261208)
    weights = [torch.randn(256, 128, generator=g).cuda() for _ in range(3)]
    Ls = []
    for _ in weights:
        A = torch.randn(256, 256, generator=g) / 64
        Ls.append(torch.tril(A, diagonal=-1).contiguous().cuda())      # zero diagonal: later rows feed earlier
    batched = F._ldlq_split_batch(weights, Ls, code, 512)
    assert len({tr.untyped_storage().data_ptr() for _, tr, _ in batched}) == len(weights)
    for w, L, (wq, tr, sr) in zip(weights, Ls, batched):
        wq_ref, tr_ref, sr_ref = F._ldlq_split_impl(w, L, code, 512, direct_trellis=True)
        assert torch.equal(wq.view(torch.int32), wq_ref.view(torch.int32))
        assert torch.equal(tr, tr_ref) and torch.equal(sr.view(torch.int32), sr_ref.view(torch.int32))
    # A tile the beam kernel cannot settle (a target near 1e18 row scales, fed back from a later row) sends the
    # whole batch back for the per-matrix (pmsplit) retry.
    Ls[1][200, 100] = 1e18
    assert F._ldlq_split_batch(weights, Ls, code, 512) is None


def test_other_codebooks_quantize_each_entry_in_order():
    items = [(_weight(256, 256, 1), _raw(256, 2)), (_weight(256, 256, 3), _raw(256, 4))]
    alone = [glm5_core.quantize_projection(w, r, bits=4, device="cuda:0", codebook="mul1") for w, r in items]
    for a, b in zip(alone, glm5_core.quantize_projections(items, bits=4, device="cuda:0", codebook="mul1")):
        _same(a, b)
    assert Q.quantize_exl3_many([]) == []


def _fitq_entries(bits_list, *, args=None, seed=400):
    out = []
    for index, bits in enumerate(bits_list):
        weight = _weight(256, 256, seed + index).float().T.contiguous()
        raw = _raw(256, seed + 50 + index)
        raw["single_use"] = True
        entry_args = args if args is not None else {}
        entry_args.update({"K": bits, "seed": 787, "sigma_reg": .025, "devices": [torch.device("cuda:0")],
                           "codebook": "fitq", "rotation": (128, 128)})
        out.append((weight, raw, entry_args))
    return out


def test_shared_quant_args_fall_back_to_the_sequential_pattern():
    # One quant_args mapping reused across entries is a valid sequential pattern: each call's metrics are read
    # before the next call overwrites the mapping. The batch must not prepare them all before finishing any.
    shared = {}
    expected = []
    for weight, raw, args in _fitq_entries((4, 4, 4), args=shared):
        _, err, packed = F.quantize_fitq(weight, raw, args)
        expected.append((err, packed, dict(args["error_metrics"])))
    shared_b = {}
    got = F.quantize_fitq_many(_fitq_entries((4, 4, 4), args=shared_b))
    for (err, packed, _), (_, err_b, packed_b) in zip(expected, got):
        assert err == err_b and all(torch.equal(packed[k], packed_b[k]) for k in packed)
    assert shared_b["error_metrics"] == expected[-1][2]


def test_batches_are_bounded_by_count_and_bytes(monkeypatch):
    sizes = []
    real = F._ldlq_split_batch
    def recording(weights, Ls, code, keep):
        sizes.append(len(weights))
        return real(weights, Ls, code, keep)
    monkeypatch.setattr(F, "_ldlq_split_batch", recording)
    expected = [F.quantize_fitq(w, r, a)[2] for w, r, a in _fitq_entries((4,) * 5)]
    got = F.quantize_fitq_many(_fitq_entries((4,) * 5), max_batch=2)
    assert sizes == [2, 2]                                   # the lone tail runs as quantize_fitq
    sizes.clear()
    two = 2 * F.batch_entry_bytes(256, 256)
    got_bytes = F.quantize_fitq_many(_fitq_entries((4,) * 5), max_batch_bytes=two + 1)
    assert sizes == [2, 2]
    for packed, (_, _, a), (_, _, b) in zip(expected, got, got_bytes):
        assert all(torch.equal(packed[k], a[k]) and torch.equal(packed[k], b[k]) for k in packed)


@pytest.mark.parametrize("keep", [512, 1024])
def test_a_retry_tile_in_a_batch_falls_back_through_the_public_api(monkeypatch, keep):
    # Every batched launch (wider than one matrix) reports an unsettled tile; single-matrix launches do not.
    real_ext = F._ext()
    wide = []
    class Ext:
        def __getattr__(self, name):
            return getattr(real_ext, name)
        def fitq_encode_ldlq_block(self, b_w, comp, srow, b_q, diff, words, trellis, status, *rest):
            real_ext.fitq_encode_ldlq_block(b_w, comp, srow, b_q, diff, words, trellis, status, *rest)
            if b_w.shape[1] > 384:
                wide.append(b_w.shape[1])
                status.bitwise_or_(2)
        def fitq_split_encode_ldlq_block(self, b_w, comp, srow, b_q, diff, states, status, *rest):
            real_ext.fitq_split_encode_ldlq_block(b_w, comp, srow, b_q, diff, states, status, *rest)
            if b_w.shape[1] > 384:
                wide.append(b_w.shape[1])
                status.bitwise_or_(2)
    items = [(_weight(384, 256, 600 + i), _raw(256, 700 + i)) for i in range(3)]
    options = dict(bits=4, device="cuda:0", codebook="fitq", rotation=(128, 128), fitq_keep=keep)
    alone = [glm5_core.quantize_projection(w, r, **options) for w, r in items]
    monkeypatch.setattr(F, "_ext", lambda: Ext())
    monkeypatch.setattr(F.fitq_q, "_ext", lambda: Ext())
    batched = glm5_core.quantize_projections(items, **options)
    assert wide                                               # the batch ran, was handed back, and refit alone
    for a, b in zip(alone, batched):
        _same(a, b)


def test_the_fitq_codebook_honours_swap_to_device_and_save_reg(monkeypatch):
    # The registry's FITQ quantize forwards the shared body's placement and diagnostic options.
    from gptqmodel.exllamav3.modules.quant.exl3_lib.codebooks import fitq as plugin
    saved = []
    monkeypatch.setattr(Q, "save_tensor_image", lambda tensor, path: saved.append((tuple(tensor.shape), path)))
    (weight, raw, args), = _fitq_entries((4,), seed=900)
    _, err, packed = Q.quantize_exl3(weight, raw, args, return_weight_q=False)
    (weight_b, raw_b, args_b), = _fitq_entries((4,), seed=900)
    _, err_b, packed_b = plugin.FITQ.quantize(weight_b.cpu(), raw_b, args_b, False,
                                              swap_to_device=torch.device("cuda:0"), save_reg="reg.png")
    assert saved == [((256, 256), "reg.png")]
    assert err == err_b and all(torch.equal(packed[k], packed_b[k].to(packed[k].device)) for k in packed)


def test_quantize_projections_consumes_items_in_bounded_chunks(monkeypatch):
    pulled, calls = [], []
    pairs = [(_weight(256, 256, 800 + i), _raw(256, 850 + i)) for i in range(5)]
    alone = [glm5_core.quantize_projection(w, r, bits=4, device="cuda:0", codebook="fitq", rotation=(128, 128)) for w, r in pairs]
    def lazy():
        for pair in pairs:
            pulled.append(1)
            yield pair
    real = Q.quantize_exl3_many
    def recording(entries, **kwargs):
        calls.append((len(entries), len(pulled)))
        return real(entries, **kwargs)
    monkeypatch.setattr(Q, "quantize_exl3_many", recording)
    batched = glm5_core.quantize_projections(lazy(), bits=4, device="cuda:0", codebook="fitq", rotation=(128, 128), max_batch=2)
    assert calls == [(2, 2), (2, 4)]                       # never more than one chunk pulled ahead; the tail runs alone
    for a, b in zip(alone, batched):
        _same(a, b)


@pytest.mark.parametrize("codebook", ["fitq", "mul1"])
def test_max_batch_is_validated_on_every_path(codebook):
    one = [(_weight(256, 256, 1), _raw(256, 2))]
    for bad in (0, -1, True, 2.0):
        with pytest.raises(ValueError, match="max_batch"):
            glm5_core.quantize_projections(one, bits=4, device="cuda:0", codebook=codebook, max_batch=bad)


def test_placement_or_image_options_take_the_single_entry_path(monkeypatch):
    from gptqmodel.exllamav3.modules.quant.exl3_lib.codebooks import fitq as plugin
    monkeypatch.setattr(plugin.FitqCodebook, "quantize_many",
                        lambda *a, **k: pytest.fail("options given: no entry may be batched"))
    saved = []
    monkeypatch.setattr(Q, "save_tensor_image", lambda tensor, path: saved.append(path))
    expected = [F.quantize_fitq(w, r, a)[2] for w, r, a in _fitq_entries((4, 4), seed=950)]
    got = Q.quantize_exl3_many(_fitq_entries((4, 4), seed=950), save_reg="reg.png",
                               swap_to_device=torch.device("cuda:0"))
    assert saved == ["reg.png", "reg.png"]
    for packed, (_, _, b) in zip(expected, got):
        assert all(torch.equal(packed[k], b[k]) for k in packed)


def test_routed_experts_store_the_same_signs_and_input_scales_batch_like_one_at_a_time():
    """Routed experts store signs alone, the same ones for every expert of a shape, so one rotation serves them all.
    With input scales each projection stores its own, batched or not."""
    items = [(_weight(384, 256, 500 + e), _raw(256, 400 + e)) for e in range(3)]
    for bits in (2, 4):
        for scales in (False, True):
            alone = [glm5_core.quantize_projection(w, r, bits=bits, device="cuda:0", codebook="fitq",
                                                   rotation=(128, 128), fitq_input_scales=scales) for w, r in items]
            batched = glm5_core.quantize_projections(items, bits=bits, device="cuda:0", codebook="fitq",
                                                     rotation=(128, 128), fitq_input_scales=scales)
            for a, b in zip(alone, batched):
                _same(a, b)
            suh = [packed["suh"] for packed, _, _ in alone]
            assert all(torch.equal(s, suh[0]) for s in suh) is not scales
            assert all(bool((s.abs() == 1).all()) is not scales for s in suh)

