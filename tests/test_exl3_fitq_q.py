# SPDX-License-Identifier: Apache-2.0
"""FITQ Q codes (exl3_lib/fitq_q.py): the Q2 / Q3 value functions on the split trellis at 2 bits (no fine bits) and
3 bits (one fine bit), docs/exl3-fitq-layout.md section 3.4.

Verifies:
  - the four stored codes (q2k2, q2k3, q3k2, q3k3): their format2 constants and marker ids;
  - exact state parity of the CUDA search against the Torch reference beam (tail-biting included), for the stored
    codes and a sweep of other runtime parameters (unit, centre, delta, sc) and beam widths;
  - the Q3 search at f_bits 2 / 4 against the shipped t4 / t6 encoder;
  - tile packing, unpacking, decode and rotated reconstruction round trips;
  - boundary, heavy-tie, non-contiguous, short-ring, persistent-CTA, retry and non-finite cases;
  - fused and batched LDLQ bit-for-bit against reference LDLQ; concurrent thread safety;
  - the codebooks: FITQp (`fitq`) writes q3k2 / q3k3 at 2 / 3 bits, `fitqq2` the Q2 codes, and the stored marker value
    selects the writer.
"""

import threading

import pytest
import torch

from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq as F
from gptqmodel.exllamav3.modules.quant.exl3_lib import fitq_q as S


ALL_FOUR_CODES = [F.Q2K2, F.Q2K3, F.Q3K2, F.Q3K3]


def test_stored_q_codes_are_format2():
    """The four stored codes: format2 units (bits), centres, fine steps, marker ids and tile widths."""
    def bits(x):
        import struct
        return struct.unpack("<I", struct.pack("<f", x))[0]

    table = [(F.Q2K2, "q2", 0, 0x3E2D0722, 15.0, 0, 1022, 32), (F.Q2K3, "q2", 1, 0x3E2073F8, 18.0, 6, 1023, 48),
             (F.Q3K2, "q3", 0, 0x3E080380, 22.5, 0, 1032, 32), (F.Q3K3, "q3", 1, 0x3DF515B1, 26.5, 8, 1033, 48)]
    for code, value, f_bits, unit, centre, delta, cid, width in table:
        assert (code.value, code.f_bits, bits(code.unit), code.centre, code.delta, code.sc) == (
            value, f_bits, unit, centre, delta, 1)
        assert (code.code_id, code.tile_width, code.rate, code.name) == (cid, width, 2 + f_bits, f"fitq_{value}k{2 + f_bits}")
        assert F.CODES_BY_ID[cid] is code and F.code_of_id(cid) is code


def _make_stress_targets(code: S.QCode, n_rand: int = 12, seed: int = 20261214) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    nf = 1 << code.f_bits
    q_max = code.sc * code.cmax + code.delta * (nf - 1)
    q = torch.randint(0, q_max + 1, (64, 4), generator=g).double()
    levels = ((q - code.centre) * code.unit).float()
    mid = ((q.clamp_max(max(q_max - 1, 0)) + 0.5 - code.centre) * code.unit).float()
    row_rep = torch.randn(1, 4, generator=g).expand(64, 4).contiguous()
    special = [
        torch.zeros(64, 4),
        torch.full((64, 4), -0.0),
        torch.full((64, 4), 3.5),
        torch.full((64, 4), -3.5),
        levels,
        torch.nextafter(levels, levels - 1.0),
        torch.nextafter(levels, levels + 1.0),
        mid,
        torch.nextafter(mid, mid - 1.0),
        torch.nextafter(mid, mid + 1.0),
        torch.randn(64, 4, generator=g) * 1e-5,
        torch.randn(64, 4, generator=g) * 1e3,
        torch.randint(-2, 3, (64, 4), generator=g).float() * 0.25,
        row_rep,
    ]
    return torch.cat([torch.stack(special), torch.randn(n_rand, 64, 4, generator=g)], dim=0)


@pytest.mark.parametrize("code", ALL_FOUR_CODES, ids=lambda c: c.name)
def test_pack_unpack_and_reconstruct_cpu(code):
    g = torch.Generator().manual_seed(100 + code.qmode * 10 + code.f_bits)
    w = torch.randint(0, 1 << 32, (34, code.words), generator=g, dtype=torch.int64)
    w[0] = 0
    w[1] = 0xFFFFFFFF
    q = S.unpack_words_to_qbytes(w, code)
    assert q.shape == (34, 64, 4)
    assert bool((q[0] == 0).all())
    assert int(q.min()) >= 0
    assert int(q.max()) <= code.sc * code.cmax + code.delta * ((1 << code.f_bits) - 1)

    tr = S.words_to_trellis(w)
    assert tr.dtype == torch.int16 and tr.shape == (34, code.tile_width)
    assert torch.equal(S.trellis_to_words(tr), w)
    assert torch.equal(S.decode_trellis(tr, code), q.reshape(34, 256).to(torch.uint8))

    # Full 128 x 256 rotated matrix check
    tr_mat = S.words_to_trellis(torch.randint(0, 1 << 32, (8, 16, code.words), generator=g, dtype=torch.int64))
    srow = (torch.rand(256, generator=g) * 0.05 + 1e-3).to(torch.float16)
    wr = F.reconstruct_rotated(tr_mat, srow, code)
    assert wr.shape == (128, 256) and wr.dtype == torch.float32 and bool(torch.isfinite(wr).all())


@pytest.mark.parametrize("code", ALL_FOUR_CODES, ids=lambda c: c.name)
def test_cpu_ref_tailbiting_and_roundtrip(code):
    g = torch.Generator().manual_seed(751)
    X = torch.randn(6, 64, 4, generator=g)
    X[0] = 0.0
    st = S.encode_tiles(X, code, keep=32)
    assert st.shape == (6, 64) and st.dtype == torch.int64
    assert S.check_tailbiting(st)
    if code.f_bits == 0:
        assert bool(((st >> 32) == 0).all())
    q = S.states_to_qbytes(st, code)
    words = S.pack_states_to_words(st, code)
    assert torch.equal(S.unpack_words_to_qbytes(words, code), q)
    trellis = S.pack_states_to_trellis(st, code)
    assert torch.equal(S.decode_trellis(trellis, code), q.reshape(6, 256).to(torch.uint8))


def test_ref_matches_shipped_t4_and_t6_cpu():
    g = torch.Generator().manual_seed(42)
    X = torch.randn(4, 64, 4, generator=g)
    X[0] = 0.0
    for bits in (4, 6):
        shipped = F.FITQP_CODES[bits]
        exp_code = S.QCode(
            "q3", shipped.f_bits, shipped.unit, delta=shipped.delta, centre=shipped.centre, sc=shipped.sc,
        )
        for keep in (1, 33, 64):
            got = S.encode_tiles(X, exp_code, keep)
            want = F.encode_tiles(X, shipped, keep)
            assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("code", ALL_FOUR_CODES, ids=lambda c: c.name)
@pytest.mark.parametrize("keep", [1, 33, 128, 1024, 2048])
def test_cuda_exact_parity_all_four_codes(code, keep):
    X = _make_stress_targets(code, n_rand=12, seed=20261214 + code.qmode * 100 + code.f_bits).cuda()
    fast = S.encode_tiles(X, code, keep)
    ref = S.encode_tiles(X, code, keep, reference=True)
    assert torch.equal(fast, ref), f"state mismatch for {code.name} keep={keep}"
    assert S.check_tailbiting(fast)
    if code.f_bits == 0:
        assert bool(((fast >> 32) == 0).all())
    q = S.states_to_qbytes(fast, code)
    assert torch.equal(S.unpack_words_to_qbytes(S.pack_states_to_words(fast, code), code), q)
    # Exact score equality
    v_fast = S.qbytes_to_values(q, code)
    v_ref = S.qbytes_to_values(S.states_to_qbytes(ref, code), code)
    assert torch.equal(v_fast.view(torch.int32), v_ref.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_runtime_parameter_sweep():
    """Verify runtime step (unit), centre, delta, sc, and beam width are honored dynamically."""
    g = torch.Generator().manual_seed(7510)
    X = torch.randn(16, 64, 4, generator=g).cuda()
    X[0] = 0.0
    X[1] = X[1].round()
    configs = [
        S.QCode("q2", 0, 0.145, delta=0, centre=14.5, sc=1),
        S.QCode("q2", 0, 0.075, delta=0, centre=30.0, sc=2),
        S.QCode("q2", 1, 0.132, delta=3, centre=16.5, sc=1),
        S.QCode("q2", 1, 0.118, delta=8, centre=19.0, sc=1),
        S.QCode("q2", 1, 0.062, delta=5, centre=32.5, sc=2),
        S.QCode("q3", 0, 0.121, delta=0, centre=22.5, sc=1),
        S.QCode("q3", 1, 0.111, delta=4, centre=24.5, sc=1),
        S.QCode("q3", 1, 0.098, delta=11, centre=28.0, sc=1),
        S.QCode("q3", 1, 0.055, delta=7, centre=48.5, sc=2),
    ]
    for code in configs:
        for keep in (64, 512):
            fast = S.encode_tiles(X, code, keep)
            ref = S.encode_tiles(X, code, keep, reference=True)
            assert torch.equal(fast, ref), (code, keep)
            assert S.check_tailbiting(fast)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_matches_shipped_t4_and_t6():
    g = torch.Generator().manual_seed(7511)
    X = torch.randn(20, 64, 4, generator=g).cuda()
    X[0] = 0.0
    for bits in (4, 6):
        shipped = F.FITQP_CODES[bits]
        exp_code = S.QCode(
            "q3", shipped.f_bits, shipped.unit, delta=shipped.delta, centre=shipped.centre, sc=shipped.sc,
        )
        for keep in (512, 1024):
            assert torch.equal(S.encode_tiles(X, exp_code, keep), F.encode_tiles(X, shipped, keep))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("code", ALL_FOUR_CODES, ids=lambda c: c.name)
def test_cuda_persistent_cta_and_fused_ldlq_exact(code):
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    B = max(256, sm_count * 2 + 32)
    g = torch.Generator().manual_seed(7512 + code.qmode * 10 + code.f_bits)
    # Mix random + heavy-tie tiles across persistent CTA waves
    base = _make_stress_targets(code, n_rand=18, seed=7513 + code.qmode).cuda()
    X_big = base.repeat((B + base.shape[0] - 1) // base.shape[0], 1, 1)[:B].contiguous()
    for keep in (128, 1024):
        st_fast = S.encode_tiles_batch(X_big, code, keep, segments=[64, B - 64])
        st_ref_base = S.encode_tiles(base, code, keep, reference=True)
        st_ref = st_ref_base.repeat((B + base.shape[0] - 1) // base.shape[0], 1)[:B]
        assert torch.equal(st_fast, st_ref)

    # Fused LDLQ vs reference LDLQ
    W = (torch.randn(256, 256, generator=g) * 0.05).cuda()
    L = torch.tril(torch.randn(256, 256, generator=g) * 0.01, diagonal=-1).contiguous().cuda()
    wq_fast, st_fast, sr_fast = S.ldlq_q(W, L, code, keep=128, reference=False)
    wq_ref, st_ref, sr_ref = S.ldlq_q(W, L, code, keep=128, reference=True)
    assert torch.equal(wq_fast.view(torch.int32), wq_ref.view(torch.int32))
    assert torch.equal(st_fast, st_ref)
    assert torch.equal(sr_fast.view(torch.int32), sr_ref.view(torch.int32))

    # Batched lockstep LDLQ vs per-matrix LDLQ
    Ws = [(torch.randn(256, 128, generator=g) * 0.05).cuda() for _ in range(3)]
    Ls = [torch.tril(torch.randn(256, 256, generator=g) * 0.01, diagonal=-1).contiguous().cuda() for _ in range(3)]
    batched = S.ldlq_q_batch(Ws, Ls, code, keep=128)
    assert batched is not None and len(batched) == 3
    for w, lm, (wq_b, st_b, sr_b) in zip(Ws, Ls, batched):
        wq_1, st_1, sr_1 = S.ldlq_q(w, lm, code, keep=128, reference=False)
        assert torch.equal(wq_b.view(torch.int32), wq_1.view(torch.int32))
        assert torch.equal(st_b, st_1)
        assert torch.equal(sr_b.view(torch.int32), sr_1.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_edge_cases_retry_nonfinite_short_and_noncontiguous():
    from gptqmodel.exllamav3.ext import exllamav3_ext as ext

    code = F.Q2K3
    g = torch.Generator().manual_seed(7514)
    X = torch.randn(8, 64, 4, generator=g).cuda()

    # Non-contiguous views
    X_slice = torch.randn(16, 64, 4, generator=g).cuda()[::2]
    X_trans = torch.randn(64, 8, 4, generator=g).cuda().transpose(0, 1)
    assert not X_slice.is_contiguous() and not X_trans.is_contiguous()
    for X_nc in (X_slice, X_trans):
        assert torch.equal(S.encode_tiles(X_nc, code, 128), S.encode_tiles(X_nc.contiguous(), code, 128, reference=True))

    # Short rings n = 8, 32
    for n_short in (8, 32):
        xs = X[:4, :n_short, :].contiguous()
        assert torch.equal(S.encode_tiles(xs, code, 128), S.encode_tiles(xs, code, 128, reference=True))

    # Recoverable > X_LIMIT retry
    X_big = X.clone()
    X_big[5, 11, 2] = 2e15
    _, retry_idx = ext.fitq_split_encode_tiles(
        X_big, code.qmode, code.f_bits, code.sc, code.delta, 128, S._STD_FV_CPU, code.centre, code.unit,
    )
    assert retry_idx.tolist() == [5]
    assert torch.equal(S.encode_tiles(X_big, code, 128), S.encode_tiles(X_big, code, 128, reference=True))

    # Unrecoverable overflowing target raises
    X_ovf = X.clone()
    X_ovf[3, 9, 1] = 1e20
    with pytest.raises(RuntimeError):
        S.encode_tiles(X_ovf, code, 128)

    # Non-finite targets raise
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        X_bad = X.clone()
        X_bad[2, 7, 0] = bad_val
        with pytest.raises(RuntimeError, match="non-finite"):
            S.encode_tiles(X_bad, code, 128)



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_concurrent_thread_safety():
    """Concurrent multi-thread stress across same-stream and per-thread streams (GIL=0 safe contract)."""
    n_threads = 8
    codes = [ALL_FOUR_CODES[i % len(ALL_FOUR_CODES)] for i in range(n_threads)]
    inputs, refs = [], []
    for t in range(n_threads):
        g = torch.Generator().manual_seed(7520 + t)
        X = torch.randn(16, 64, 4, generator=g).cuda()
        if t == 1:
            X[3, 5, 1] = 2e15  # exercise concurrent retry alongside normal tiles
        inputs.append(X)
        refs.append(S.encode_tiles(X, codes[t], 256))
    torch.cuda.synchronize()

    for per_thread_stream in (False, True):
        barrier = threading.Barrier(n_threads)
        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            try:
                torch.cuda.set_device(0)
                stream = torch.cuda.Stream(device=0) if per_thread_stream else torch.cuda.current_stream(0)
                barrier.wait()
                with torch.cuda.stream(stream):
                    for it in range(4):
                        out = S.encode_tiles(inputs[idx], codes[idx], 256)
                        assert torch.equal(out, refs[idx]), f"thread {idx} iter {it} mismatch"
                stream.synchronize()
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert not errors, f"concurrent errors (per_thread_stream={per_thread_stream}): {errors!r}"


def test_fitq_family_codebooks_select_by_marker_value_cpu():
    """FITQp (`fitq`) writes q3k2 / q3k3 at 2 / 3 bits and owns the SyAv t2 / t3 ids for decode; `fitqq2` writes the
    Q2 codes. Both share the `fitq` marker: the stored value selects the codebook, and no codebook claims an unknown
    value."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib import codebooks as cb

    assert "fitqq2" in cb.codebook_names() and "fitqq3" not in cb.codebook_names()
    assert cb.codebook_tensor_suffixes() == ("mcg", "mul1", "fitq", "fitq_srow")

    fitq, q2 = cb.get_codebook("fitq"), cb.get_codebook("fitqq2")
    assert q2.marker_suffix == "fitq" and q2.extra_suffixes == ("fitq_srow",)
    assert [b for b in range(1, 9) if q2.supports(b)] == [2, 3] and not q2.supports(True)
    assert q2.marker(2) == ("fitq", 1022) and q2.marker(3) == ("fitq", 1023)
    assert q2.code(2) == "fitq_q2k2" and q2.code(3) == "fitq_q2k3"
    assert q2.tile_width(2) == 32 and q2.tile_width(3) == 48
    assert fitq.marker(2) == ("fitq", 1032) and fitq.marker(3) == ("fitq", 1033) and fitq.marker(2.5) == ("fitq", 25)
    assert fitq.tile_width(2) == 32 and fitq.tile_width(3) == 48 and fitq.tile_width(2.5) == 40
    assert fitq.marker_values == {1032, 25, 1033, 4, 6, 8, 2, 3}

    base = {"trellis": torch.empty(0), "suh": torch.empty(0), "svh": torch.empty(0), "fitq_srow": torch.empty(0)}
    for value, owner in ((4, "fitq"), (2, "fitq"), (3, "fitq"), (25, "fitq"), (1032, "fitq"), (1033, "fitq"),
                         (1022, "fitqq2"), (1023, "fitqq2")):
        assert cb.codebook_for_tensors({**base, "fitq": torch.tensor(value, dtype=torch.int32)}).name == owner
    with pytest.raises(ValueError, match="no EXL3 codebook claims"):
        cb.codebook_for_tensors({**base, "fitq": torch.tensor(1999, dtype=torch.int32)})
    # Name-only and metadata-only markers stand for the family's first codebook, whose validator decides.
    assert cb.codebook_for_tensors({"trellis", "suh", "svh", "fitq", "fitq_srow"}).name == "fitq"
    meta = {**base, "fitq": torch.empty((), dtype=torch.int32, device="meta")}
    assert cb.codebook_for_tensors(meta).name == "fitq"

    with pytest.raises(ValueError, match="more than one codebook"):
        cb.codebook_for_tensors({"trellis", "suh", "svh", "mcg", "fitq"})

    class _DupProbe(cb.Codebook):
        def __init__(self, name, marker_suffix, extra, vals):
            self.name, self.marker_suffix, self.extra_suffixes, self.marker_values = name, marker_suffix, extra, frozenset(vals)

    for probe in (
        _DupProbe("dup_id", "fitq", ("fitq_srow",), (1022,)),
        _DupProbe("dup_shipped", "fitq", ("fitq_srow",), (1032,)),
        _DupProbe("bad_extra", "fitq", ("other_srow",), (1999,)),
        _DupProbe("no_vals", "fitq", ("fitq_srow",), ()),
    ):
        with pytest.raises(ValueError):
            cb.register(probe)


def _synthetic(seed, n=256, rows=2048):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(n, n, generator=g) * (0.02 + 0.03 * torch.rand(n, 1, generator=g))
    acts = torch.randn(rows, n, generator=g) * torch.logspace(-1, 0.5, n)
    return W, {"H": acts.T @ acts, "count": rows}


@pytest.mark.parametrize("codebook,bits,cid", [("fitqq2", 2, 1022), ("fitqq2", 3, 1023), ("fitq", 2, 1032),
                                               ("fitq", 3, 1033)])
def test_q_codes_quantize_store_and_decode_cpu(codebook, bits, cid):
    """A registered Q codebook writes its code: marker id, tile width, storage entry name, and a decode that every
    reader (reference, torch linear, core validator) agrees on."""
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3, reconstruct_exl3_tensors
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear
    from gptqmodel.utils.kimi_k3_core_format import validate_core_tensors

    W, raw = _synthetic(7600 + cid, n=128, rows=1024)
    args = {"K": bits, "seed": 787, "sigma_reg": 0.025, "devices": ["cpu"], "codebook": codebook, "fitq_keep": 32}
    H = {"H": raw["H"].clone(), "count": raw["count"], "finalized": False, "single_use": True}
    _, _, packed = quantize_exl3(W.T.contiguous(), H, args)
    code = F.CODES_BY_ID[cid]
    assert int(packed["fitq"]) == cid and packed["trellis"].shape == (8, 8, code.tile_width)
    assert args["error_metrics"]["codebook"] == code.name
    assert F.validate_fitq_tensors(packed) is code
    assert validate_core_tensors(packed, [128, 128], codebook=codebook)["bits"] == bits
    other = "fitq" if codebook == "fitqq2" else "fitqq2"
    with pytest.raises(ValueError, match="marker value"):
        validate_core_tensors(packed, [128, 128], codebook=other)
    layer = ExllamaV3TorchLinear.from_tensors(in_features=128, out_features=128, name="p", tensors=packed)
    assert layer.tensor_storage_entry()["codebook"] == code.name
    ref = reconstruct_exl3_tensors(packed, device="cpu")
    assert torch.allclose(layer.get_weight_tensor(torch.float32), ref, atol=1e-6)
    rel = float((ref.T - W).square().sum() / W.square().sum())
    assert rel < (0.2 if bits == 2 else 0.08)


def test_meta_storage_names_shared_width_code_by_declared_name():
    """32- and 48-int16 tiles are SyAv t2 / t3 or a Q code: a metadata-only shell needs the declared code name."""
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear

    stored = {
        "p.trellis": {"shape": [8, 8, 32], "torch_dtype": "int16"},
        "p.suh": {"shape": [128], "torch_dtype": "float16"},
        "p.svh": {"shape": [128], "torch_dtype": "float16"},
        "p.fitq": {"shape": [], "torch_dtype": "int32"},
        "p.fitq_srow": {"shape": [128], "torch_dtype": "float16"},
    }
    for cls in (ExllamaV3Linear, ExllamaV3TorchLinear):
        for declared in ("fitq_q3k2", "fitq_q2k2", "fitq_t2"):
            shell = cls(in_features=128, out_features=128, name="p",
                        tensor_storage={"stored_tensors": stored, "codebook": declared})
            entry = shell.tensor_storage_entry()
            assert entry["codebook"] == declared and entry["bits_per_weight"] == 2
        shell = cls(in_features=128, out_features=128, name="p", tensor_storage={"stored_tensors": stored})
        with pytest.raises(ValueError, match="cannot name the code"):
            shell.tensor_storage_entry()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("cb_name,bits,cid", [
    ("fitqq2", 2, 1022),
    ("fitqq2", 3, 1023),
    ("fitq", 2, 1032),
    ("fitq", 3, 1033),
])
def test_cuda_q_codes_quantize_projection_and_many(cb_name: str, bits: int, cid: int):
    """End-to-end registered codebook quantize_projection, batched quantize_projections, and reconstruct."""
    from gptqmodel.utils import glm5_core, kimi_k3_core_format

    gen = torch.Generator().manual_seed(7600 + cid)
    w0 = (torch.randn(200, 256, generator=gen, dtype=torch.float32) * 0.05).cuda()
    w1 = (torch.randn(200, 256, generator=gen, dtype=torch.float32) * 0.05).cuda()
    x0 = torch.randn(512, 256, generator=gen, dtype=torch.float32).cuda()
    x1 = torch.randn(512, 256, generator=gen, dtype=torch.float32).cuda()
    h0 = {"H": (x0.T @ x0).contiguous(), "count": 512, "finalized": False}
    h1 = {"H": (x1.T @ x1).contiguous(), "count": 512, "finalized": False}

    p0, m0, e0 = glm5_core.quantize_projection(w0, h0, bits=bits, seed=787, sigma=0.025, device="cuda:0", codebook=cb_name, fitq_keep=128)
    p1, m1, e1 = glm5_core.quantize_projection(w1, h1, bits=bits, seed=787, sigma=0.025, device="cuda:0", codebook=cb_name, fitq_keep=128)
    many = glm5_core.quantize_projections([(w0, h0), (w1, h1)], bits=bits, seed=787, sigma=0.025, device="cuda:0", codebook=cb_name, fitq_keep=128)

    assert int(p0["fitq"].item()) == cid and e0["bits"] == bits
    assert m0["hessian_metric_status"] == "ok" and 0.0 < m0["hessian_weighted_relative_error"] < 0.25
    for single_p, (batch_p, _, _) in zip((p0, p1), many):
        assert set(single_p) == set(batch_p) == {"trellis", "suh", "svh", "fitq", "fitq_srow"}
        for k in single_p:
            assert torch.equal(single_p[k], batch_p[k]), f"{cb_name} K={bits} {k} single vs many mismatch"

    rec0 = kimi_k3_core_format.reconstruct_core_projection(p0, [200, 256], device="cuda:0", dtype=torch.float32, codebook=cb_name)
    assert rec0.shape == (200, 256) and bool(torch.isfinite(rec0).all())
    rel_err = float((rec0 - w0).pow(2).sum().item() / w0.pow(2).sum().item())
    assert rel_err < 0.20, f"{cb_name} K={bits} unexpectedly large rel_err={rel_err}"
