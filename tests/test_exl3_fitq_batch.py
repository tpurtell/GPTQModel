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


@pytest.mark.parametrize("bits", [4, 6])
def test_quantize_projections_matches_one_by_one(bits):
    # Gate/up-like pairs share one Hessian, plus a second geometry in the same call (its own lockstep batch).
    items = []
    for expert in range(3):
        raw = _raw(256, 100 + expert)
        items += [(_weight(384, 256, 10 * expert), raw), (_weight(384, 256, 10 * expert + 1), raw)]
    items.append((_weight(256, 384, 77), _raw(384, 78)))
    items.append((_weight(256, 384, 79), _raw(384, 80)))
    alone = [glm5_core.quantize_projection(w, r, bits=bits, device="cuda:0", codebook="fitq") for w, r in items]
    batched = glm5_core.quantize_projections(items, bits=bits, device="cuda:0", codebook="fitq")
    assert len(batched) == len(alone)
    for a, b in zip(alone, batched):
        _same(a, b)


def test_mixed_widths_and_plain8_in_one_call_match_quantize_fitq():
    def entries():
        out = []
        for index, bits in enumerate((4, 4, 6, 8, 4, 6)):
            weight = torch.zeros((256, 384), dtype=torch.float32, device="cuda")
            weight[:, :320].copy_(_weight(320, 256, 200 + index).float().T)
            raw = _raw(256, 300 + index)
            raw["single_use"] = True
            out.append((weight, raw, {"K": bits, "seed": 787, "sigma_reg": .025, "devices": [torch.device("cuda:0")],
                                      "codebook": "fitq"}))
        return out
    alone = []
    for weight, raw, args in entries():
        _, err, packed = F.quantize_fitq(weight, raw, args)
        alone.append((err, packed, args["error_metrics"]))
    many_entries = entries()
    many = F.quantize_fitq_many(many_entries)
    for (err, packed, metrics), (_, err_b, packed_b), (_, _, args) in zip(alone, many, many_entries):
        assert err == err_b and metrics == args["error_metrics"]
        assert packed.keys() == packed_b.keys() and all(torch.equal(packed[k], packed_b[k]) for k in packed)


def test_batch_ldlq_matches_per_matrix_and_hands_unsettled_tiles_back():
    code = F.CODES[4]
    g = torch.Generator().manual_seed(20261208)
    weights = [torch.randn(256, 128, generator=g).cuda() for _ in range(3)]
    Ls = []
    for _ in weights:
        A = torch.randn(256, 256, generator=g) / 64
        Ls.append(torch.tril(A, diagonal=-1).contiguous().cuda())      # zero diagonal: later rows feed earlier
    batched = F._ldlq_split_batch(weights, Ls, code, 512)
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
