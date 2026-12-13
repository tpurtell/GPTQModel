# SPDX-License-Identifier: Apache-2.0
"""Lockstep MCG / MUL1 / 3INST block LDLQ (ldlq_many / quantize_trellis_many): bit-identical to one matrix at a time.

The CPU tests drive the lockstep against an independent per-matrix LDLQ with the Torch Viterbi oracle of
tests/kernels/test_exllamav3_quantize_tiles.py as the tile encoder (FP16 and FP32 cost arithmetic). The CUDA
tests compare the lockstep and the batched public API against the shipped per-matrix path on the native kernel,
for every codebook and K2..K8 the device can encode.
"""

import importlib.util
import sys
import threading
from pathlib import Path

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize as Q
from gptqmodel.exllamav3.modules.quant.exl3_lib.codebooks import TileWorkspace
from gptqmodel.exllamav3.modules.quant.exl3_lib.codebooks import registry
from gptqmodel.exllamav3.modules.quant.exl3_lib.codebooks.base import Codebook
from gptqmodel.utils import glm5_core


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
CODEBOOKS = ("mul1", "mcg", "3inst")


def _oracle_module():
    path = Path(__file__).parent / "kernels" / "test_exllamav3_quantize_tiles.py"
    spec = importlib.util.spec_from_file_location("_exl3_tile_oracle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _OracleCodebook(Codebook):
    """The Torch Viterbi oracle as a CPU tile encoder; counts its batched calls."""

    marker_suffix = None

    def __init__(self, name, kind, fp16_acc):
        self.name, self.kind, self.fp16_acc = name, kind, fp16_acc
        self.oracle = _oracle_module()._torch_oracle

    def supports(self, bits):
        return bits in range(1, 9)

    def encode_tiles(self, tiles, bits, workspace):
        values, indices = self.oracle(tiles, bits, self.kind, fp16_acc=self.fp16_acc)
        workspace.values.copy_(values)
        workspace.indices.copy_(indices)
        return workspace.values, workspace.indices



def _reference_ldlq(weight, L, encode, buf=128):
    """Per-matrix block LDLQ written out directly (exllamav3's loop with the gather-free permutes)."""
    k, n = weight.shape
    tn = n // 16
    prod = torch.zeros((k, n), dtype=torch.float32)
    weight_q = torch.empty((k, n), dtype=torch.float32)
    encoded = torch.empty((k // 16, tn, 256), dtype=torch.int16)
    for j in range(k, 0, -buf):
        i = j - buf
        for bj in range(buf, 0, -16):
            bi = bj - 16
            comp = prod[i + bi:i + bj]
            if bj < buf:
                comp.addmm_(L[i + bj:j, i + bi:i + bj].T, weight[i + bj:j] - weight_q[i + bj:j], alpha=1.0, beta=1.0)
            rows = weight[i + bi:i + bj] + comp
            values = torch.empty((tn, 256), dtype=torch.float32)
            indices = torch.empty((tn, 256), dtype=torch.int16)
            encode(Q.tile_core_permute(rows, tn).contiguous(), TileWorkspace(values, indices))
            weight_q[i + bi:i + bj] = Q.tile_core_permute_i(values, tn, n)
            encoded[(i + bi) // 16] = indices
        if i > 0:
            prod[:i].addmm_(L[i:j, :i].T, weight[i:j] - weight_q[i:j], alpha=1.0, beta=1.0)
    return weight_q, encoded


def _matrices(k, widths, seed, device="cpu", scale=64.0):
    g = torch.Generator().manual_seed(seed)
    weights = [torch.randn(k, n, generator=g).to(device) for n in widths]
    Ls = [torch.tril(torch.randn(k, k, generator=g) / scale, diagonal=-1).contiguous().to(device) for _ in widths]
    return weights, Ls


def _bits_equal(a, b):
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    return torch.equal(a, b)


@pytest.fixture(scope="module")
def single_thread_oracle():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("fp16_acc", [True, False], ids=["fp16-cost", "fp32-cost"])
@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("kind", ["mul1", "mcg"])
def test_lockstep_matches_per_matrix_ldlq_on_the_cpu_oracle(monkeypatch, kind, bits, fp16_acc, single_thread_oracle):
    book = _OracleCodebook(f"oracle-{kind}", kind, fp16_acc)
    monkeypatch.setitem(registry._CODEBOOKS, book.name, book)
    steps = []

    def reference(rows, out_rows, out_indices, K, codebook, status):
        steps.append(tuple(rows.shape))
        Q._quantize_rows_batch_reference(rows, out_rows, out_indices, K, codebook, status)
    monkeypatch.setattr(Q, "quantize_rows_batch", reference)
    # Two 16-row steps per span and two spans, so both feedback GEMMs run.
    weights, Ls = _matrices(64, (128, 128, 128), 31 + bits)
    args = {"K": bits, "codebook": book.name, "buf_size_k": 32}
    quant, encoded, ok = Q.ldlq_many(weights, Ls, args)
    assert steps == [(3, 16, 128)] * 4                       # one batched step call for all matrices
    assert ok.tolist() == [True, True, True]
    for weight, L, weight_q, codes in zip(weights, Ls, quant, encoded):
        ref_q, ref_codes = _reference_ldlq(weight, L, lambda t, ws: book.encode_tiles(t, bits, ws), buf=32)
        assert _bits_equal(weight_q, ref_q) and torch.equal(codes, ref_codes)


def test_reference_step_status_flags_nonfinite_rows(monkeypatch):
    book = _OracleCodebook("oracle-status", "mul1", True)
    rows = torch.randn(2, 16, 128, generator=torch.Generator().manual_seed(5))
    rows[1, 3, 7] = float("inf")
    out_rows, out_indices = torch.empty_like(rows), torch.empty((2, 8, 256), dtype=torch.int16)
    status = torch.zeros(2, dtype=torch.int32)
    Q._quantize_rows_batch_reference(rows, out_rows, out_indices, 4, book, status)
    assert status.tolist() == [0, Q.EXL3_TILE_STATUS_NONFINITE]


@cuda
def test_host_copy_is_a_cpu_copy():
    source = torch.randn(48, 32, device="cuda").t()
    copy = Q._host_copy(source)
    assert copy.device.type == "cpu" and copy.stride() == source.cpu().stride()
    assert torch.equal(copy.view(torch.int32), source.cpu().view(torch.int32))
    host = torch.randn(4, 4)
    assert Q._host_copy(host) is host


def test_batch_key_admits_only_lockstep_safe_matrices():
    args = {"K": 4, "seed": 787, "devices": [torch.device("cuda:0")], "codebook": "mul1"}
    weight = torch.empty((4096, 2048), device="meta")
    assert Q._trellis_batch_key(weight, args) == (4, 4096, 2048, 128, "cuda:0", "mul1", "gss")
    assert Q._trellis_batch_key(weight, {**args, "buf_size_k": 64}) == (4, 4096, 2048, 64, "cuda:0", "mul1", "gss")
    assert Q._trellis_batch_key(weight, dict(args, g_scale_mode="fast_batch"))[-1] == "fast_batch"
    assert Q._trellis_batch_key(weight, {k: v for k, v in args.items() if k != "seed"}) is None
    assert Q._trellis_batch_key(weight, {**args, "devices": ["cuda:0", "cuda:1"]}) is None
    assert Q._trellis_batch_key(weight, {**args, "devices": ["cpu"]}) is None
    assert Q._trellis_batch_key(torch.empty((32768, 16384), device="meta"), args) is None    # CPU offload
    assert Q._trellis_batch_key(torch.empty((4096, 2000), device="meta"), args) is None      # n % 128


# ------------------------------------------------------------------------------------------------ CUDA

def _device_bits():
    """K the native encoder can run on this device (K1 needs more shared memory than most GPUs allow)."""
    props = torch.cuda.get_device_properties(0)
    limit = getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    return [bits for bits in range(1, 9)
            if 2 * (65536 >> bits) * 2 + (704 if not (bits == 2 and 65536 <= limit < 66240) else 0)
            + (1024 * 5 if bits >= 7 else 0) <= limit]


def _scalar_ldlq(weight, L, args):
    return Q.ldlq(weight, L, {**args, "devices": [weight.device]})


@cuda
@pytest.mark.parametrize("codebook", CODEBOOKS)
def test_lockstep_matches_ldlq_on_the_native_kernel(codebook):
    for bits in _device_bits():
        weights, Ls = _matrices(256, (384, 384, 384), 1000 + bits, device="cuda")
        args = {"K": bits, "codebook": codebook}
        quant, encoded, ok = Q.ldlq_many(weights, Ls, {**args, "devices": [weights[0].device]})
        assert ok.tolist() == [True] * 3
        for weight, L, weight_q, codes in zip(weights, Ls, quant, encoded):
            ref_q, ref_codes = _scalar_ldlq(weight, L, args)
            assert _bits_equal(weight_q, ref_q), (codebook, bits)
            assert torch.equal(codes, ref_codes), (codebook, bits)


@cuda
def test_lockstep_never_waits_on_the_host():
    weights, Ls = _matrices(256, (256, 256), 7, device="cuda")
    args = {"K": 4, "codebook": "mul1", "devices": [weights[0].device]}
    Q.ldlq_many(weights, Ls, args)                       # warm the workspace and the extension
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        quant, encoded, ok = Q.ldlq_many(weights, Ls, args)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert ok.tolist() == [True, True]


@cuda
def test_a_nonfinite_matrix_is_flagged_alone():
    weights, Ls = _matrices(256, (256, 256, 256), 11, device="cuda")
    Ls[1][200, 100] = float("nan")
    args = {"K": 4, "codebook": "mcg", "devices": [weights[0].device]}
    quant, encoded, ok = Q.ldlq_many(weights, Ls, args)
    assert ok.tolist() == [True, False, True]
    with pytest.raises(RuntimeError, match="non-finite"):
        _scalar_ldlq(weights[1], Ls[1], args)
    for m in (0, 2):
        ref_q, ref_codes = _scalar_ldlq(weights[m], Ls[m], args)
        assert _bits_equal(quant[m], ref_q) and torch.equal(encoded[m], ref_codes)


def _raw(inputs, seed, rows=None, zero=False):
    g = torch.Generator().manual_seed(seed)
    rows = rows or 4 * inputs
    X = torch.randn(rows, inputs, generator=g) * (1 + torch.rand(inputs, generator=g))
    H = torch.zeros(inputs, inputs) if zero else (X.T @ X).float()
    return {"H": H.cuda(), "count": rows, "finalized": False}


def _entries(codebook, bits_list, *, shapes=((256, 384),), seed=400, args=None, single_use=True):
    out = []
    for index, bits in enumerate(bits_list):
        inputs, outputs = shapes[index % len(shapes)]
        g = torch.Generator().manual_seed(seed + index)
        weight = (torch.randn(inputs, outputs, generator=g) / 8).cuda()
        raw = _raw(inputs, seed + 50 + index)
        raw["single_use"] = single_use
        entry_args = args if args is not None else {}
        entry_args.update({"K": bits, "seed": 787, "sigma_reg": .025, "devices": [torch.device("cuda:0")],
                           "codebook": codebook, "apply_out_scales": None})
        out.append((weight, raw, entry_args))
    return out


def _alone(entries, return_weight_q=False):
    results = []
    for weight, raw, args in entries:
        weight_q, err, packed = Q.quantize_exl3(weight, raw, args, return_weight_q)
        results.append((weight_q, err, packed, args))
    return results


def _assert_same(alone, many, many_args):
    assert len(alone) == len(many)
    for (wq, err, packed, args), (wq_b, err_b, packed_b), args_b in zip(alone, many, many_args):
        assert err == err_b and args == args_b
        assert packed.keys() == packed_b.keys()
        for key in packed:
            assert packed[key].dtype == packed_b[key].dtype and torch.equal(packed[key], packed_b[key]), key
        assert (wq is None) == (wq_b is None) and (wq is None or _bits_equal(wq, wq_b))


@cuda
@pytest.mark.parametrize("codebook", CODEBOOKS)
def test_quantize_exl3_many_matches_quantize_exl3(codebook):
    bits_list = [b for b in _device_bits() if b >= 2]
    # Three shapes: two lockstep batches of two and a lone matrix, every K the device runs.
    shapes = ((256, 384), (256, 128), (384, 256))
    for bits in bits_list:
        alone = _alone(_entries(codebook, [bits] * 5, shapes=shapes, seed=500 + bits))
        entries = _entries(codebook, [bits] * 5, shapes=shapes, seed=500 + bits)
        many_args = [args for _, _, args in entries]
        many = Q.quantize_exl3_many(entries)
        assert entries == [None] * 5
        _assert_same(alone, many, many_args)


@cuda
def test_mixed_widths_weight_q_and_a_fallback_hessian_match_quantize_exl3():
    def entries():
        out = _entries("mul1", (4, 4, 6, 4, 6, 3), seed=600)
        out[2] = (out[2][0], _raw(256, 9, zero=True) | {"single_use": True}, out[2][2])   # Hessian falls back
        return out
    alone = _alone(entries(), return_weight_q=True)
    assert alone[2][3]["q_fallback"] and not alone[0][3]["q_fallback"]
    many_entries = entries()
    many_args = [args for _, _, args in many_entries]
    _assert_same(alone, Q.quantize_exl3_many(many_entries, return_weight_q=True), many_args)


@cuda
def test_shared_mappings_and_unseeded_entries_take_the_sequential_path(monkeypatch):
    calls = []
    real = Q.ldlq_many
    monkeypatch.setattr(Q, "ldlq_many", lambda *a, **k: calls.append(1) or real(*a, **k))
    shared = {}
    expected = []
    for weight, raw, args in _entries("mcg", (4, 4, 4), args=shared):
        _, err, packed = Q.quantize_exl3(weight, raw, args, False)
        expected.append((err, packed, dict(args["error_metrics"])))
    shared_b = {}
    got = Q.quantize_exl3_many(_entries("mcg", (4, 4, 4), args=shared_b))
    for (err, packed, _), (_, err_b, packed_b) in zip(expected, got):
        assert err == err_b and all(torch.equal(packed[k], packed_b[k]) for k in packed)
    assert shared_b["error_metrics"] == expected[-1][2] and not calls
    unseeded = _entries("mcg", (4, 4))
    for _, _, args in unseeded:
        del args["seed"]
    Q.quantize_exl3_many(unseeded)
    assert not calls


@cuda
def test_batches_are_bounded_by_count_and_bytes(monkeypatch):
    sizes = []
    real = Q.ldlq_many
    monkeypatch.setattr(Q, "ldlq_many", lambda w, L, a: sizes.append(len(w)) or real(w, L, a))
    expected = _alone(_entries("mul1", (4,) * 5, shapes=((256, 256),)))
    got = Q.quantize_trellis_many(_entries("mul1", (4,) * 5, shapes=((256, 256),)), max_batch=2)
    assert sizes == [2, 2]                                   # the lone tail runs as the single-matrix body
    sizes.clear()
    two = 2 * Q.trellis_batch_entry_bytes(256, 256)
    got_bytes = Q.quantize_trellis_many(_entries("mul1", (4,) * 5, shapes=((256, 256),)), max_batch_bytes=two + 1)
    assert sizes == [2, 2]
    for (_, _, packed, _), (_, _, a), (_, _, b) in zip(expected, got, got_bytes):
        assert all(torch.equal(packed[k], a[k]) and torch.equal(packed[k], b[k]) for k in packed)
    for bad in (0, True, 1.5):
        with pytest.raises(ValueError, match="max_batch"):
            Q.quantize_trellis_many([], max_batch=bad)


@cuda
def test_a_nonfinite_batch_member_raises_the_ldlq_error_in_entry_order(monkeypatch):
    real = Q.ldlq_many

    def poisoned(weights, Ls, args):
        Ls[1][100, 50] = float("nan")
        return real(weights, Ls, args)
    monkeypatch.setattr(Q, "ldlq_many", poisoned)
    entries = _entries("mul1", (4, 4, 4), seed=700)
    many_args = [args for _, _, args in entries]
    with pytest.raises(RuntimeError, match="ldlq encountered non-finite"):
        Q.quantize_exl3_many(entries)
    # As one matrix at a time: the first is finished, the failing one raised, the last never finished.
    assert "error_metrics" in many_args[0] and "error_metrics" not in many_args[1]
    assert "error_metrics" not in many_args[2]


@cuda
@pytest.mark.parametrize("codebook", ["mul1", "mcg"])
def test_quantize_projections_batches_trellis_codebooks_bit_identically(codebook, monkeypatch):
    # The MCQ seam: gate/up pairs share a raw Hessian; down has the other geometry (its own batch).
    calls = []
    real = Q.ldlq_many
    monkeypatch.setattr(Q, "ldlq_many", lambda w, L, a: calls.append(len(w)) or real(w, L, a))
    g = torch.Generator().manual_seed(42)
    items = []
    for expert in range(3):
        raw = _raw(256, 100 + expert)
        items += [((torch.randn(384, 256, generator=g) / 8).bfloat16().cuda(), raw),
                  ((torch.randn(384, 256, generator=g) / 8).bfloat16().cuda(), raw)]
    items.append(((torch.randn(256, 384, generator=g) / 8).bfloat16().cuda(), _raw(384, 78)))
    items.append(((torch.randn(256, 384, generator=g) / 8).bfloat16().cuda(), _raw(384, 80)))
    alone = [glm5_core.quantize_projection(w, r, bits=4, device="cuda:0", codebook=codebook) for w, r in items]
    assert not calls
    batched = glm5_core.quantize_projections(items, bits=4, device="cuda:0", codebook=codebook)
    assert sorted(calls) == [2, 6]
    for (packed_a, metrics_a, evidence_a), (packed_b, metrics_b, evidence_b) in zip(alone, batched):
        assert packed_a.keys() == packed_b.keys()
        assert all(torch.equal(packed_a[k], packed_b[k]) for k in packed_a)
        assert metrics_a == metrics_b and evidence_a == evidence_b


@cuda
def test_concurrent_workers_match_sequential():
    """Four worker threads, each its own quantization stream, batching at once (free-threaded on 3.14t)."""
    def make(worker):
        return _entries("mul1" if worker % 2 else "mcg", (4, 4, 6, 4), seed=1000 + 10 * worker)
    expected = [_alone(make(worker)) for worker in range(4)]
    results, errors = [None] * 4, []

    def run(worker):
        try:
            entries = make(worker)
            results[worker] = Q.quantize_exl3_many(entries)
        except BaseException as error:              # surfaced below
            errors.append(error)
    threads = [threading.Thread(target=run, args=(worker,)) for worker in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors
    for worker in range(4):
        for (_, err, packed, _), (_, err_b, packed_b) in zip(expected[worker], results[worker]):
            assert err == err_b and all(torch.equal(packed[k], packed_b[k]) for k in packed)
    gil = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(f"GIL enabled: {gil}")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("side", ["l", "r"])
@pytest.mark.parametrize("oom", [False, True])
def test_preapply_strided_in_place(monkeypatch, dtype, side, oom):
    data = torch.randn((96, 64), generator=torch.Generator().manual_seed(11), dtype=dtype).T
    had = Q.get_hadamard_dt(32, data.device, dtype, 32 ** -0.5)
    if side == "l":
        expected = torch.cat([had @ block for block in data.split(32)])
    else:
        expected = torch.cat([block @ had for block in data.split(32, dim=1)], dim=1)
    original = torch.Tensor.__matmul__

    def matmul(a, b):
        if a.ndim == 3 or b.ndim == 3:
            raise torch.OutOfMemoryError
        return original(a, b)

    if oom:
        monkeypatch.setattr(torch.Tensor, "__matmul__", matmul)
    getattr(Q, f"blockwise_preapply_had_{side}_")(data, 32)
    torch.testing.assert_close(data, expected, rtol=1e-6, atol=1e-6)


def test_tile_batch_permutation_matches_gather():
    source = torch.arange(48 * 128).reshape(48, 128)
    expected = source.view(3, 16, 8, 16).transpose(1, 2).reshape(-1, 256)[:, Q.tensor_core_perm("cpu")]
    actual = Q.tile_core_permute(source, 8)
    assert torch.equal(actual, expected)
    assert torch.equal(Q.tile_core_permute_i(actual, 8, 128), source)


@cuda
def test_fallback_quant_batches_whole_tile_rows(monkeypatch):
    device = torch.device("cuda:0")
    weight = torch.randn(528, 2048, generator=torch.Generator().manual_seed(8)).to(device)
    args = {"K": 8, "devices": [device], "codebook": "mcg"}
    calls = []
    original = Q.quantize_tiles_multigpu

    def encode(tiles, args):
        calls.append(len(tiles))
        return original(tiles, args)

    monkeypatch.setattr(Q, "quantize_tiles_multigpu", encode)
    values, indices = Q.fallback_quant(weight, device, args)
    assert calls == [4096, 128]
    for i, block in enumerate(weight.split(16)):
        expected, codes = Q.quantize_tiles(Q.tile_core_permute(block, 128), args)
        assert torch.equal(indices[i], codes)
        assert _bits_equal(values[16 * i:16 * (i + 1)], Q.tile_core_permute_i(expected, 128, 2048))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_tile_split_stages_only_remote_suffix(monkeypatch):
    devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    args = {"K": 8, "devices": devices, "codebook": "mul1"}
    source = torch.randn(64, 256, generator=torch.Generator().manual_seed(26)).to(devices[0])
    with pytest.raises(ValueError, match="first quantization device"):
        Q.quantize_tiles_multigpu(source, dict(args, devices=devices[::-1]))
    ref, codes = Q.quantize_tiles(source, args)
    original = Q.get_pinned
    staged = []

    def pinned(count):
        staged.append(count)
        return original(count)

    monkeypatch.setattr(Q, "get_pinned", pinned)
    for ratios in ([1, 1], [1, 0], [0, 1], [3, 1]):
        values, indices = Q.quantize_tiles_multigpu(source, dict(args, device_ratios=ratios))
        assert _bits_equal(values, ref)
        assert torch.equal(indices, codes)
    assert staged == [32, 64, 16]

    main, remote = map(Q.get_quant_stream, devices)
    waits = []
    wait_stream = torch.cuda.Stream.wait_stream

    def track_wait(stream, other):
        waits.append((stream, other))
        wait_stream(stream, other)

    class FailedEncoder:
        def encode_tiles(self, tiles, bits, workspace):
            assert tiles.device == devices[1]
            raise RuntimeError("remote encode failed")

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", track_wait)
    monkeypatch.setattr(Q, "codebook_for_quant_args", lambda _: FailedEncoder())
    with pytest.raises(RuntimeError, match="remote encode failed"):
        Q.quantize_tiles_multigpu(source, dict(args, device_ratios=[0, 1]))
    assert (main, remote) in waits
