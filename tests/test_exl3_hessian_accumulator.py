# SPDX-License-Identifier: Apache-2.0
"""Independent FP64 matrix oracles, reduction boundaries and storage ties."""
import pytest
import torch

from gptqmodel.utils import exl3_hessian as module


Accumulator = module.BoundedHessianAccumulator


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_all_rows_are_bounded_fp32_products_with_fp32_owned_storage(monkeypatch, dtype):
    x = torch.linspace(-2, 2, 301 * 16).reshape(301, 16).to(dtype)
    actual = []
    mm = torch.mm

    def observed(left, right, *a, **kw):
        actual.append(right.clone())
        assert left.dtype == right.dtype == torch.float32
        assert torch.equal(left, right.T)
        return mm(left, right, *a, **kw)

    monkeypatch.setattr(torch, "mm", observed)
    state = Accumulator(16, device="cpu")
    state.add(x[:200])
    state.update(x[200:])
    assert [len(p) for p in actual] == [128, 72, 101]
    assert torch.equal(torch.cat(actual), x.float()) and state.count == 301
    result = state.snapshot()
    oracle = x.double().T @ x.double()
    assert result.dtype == torch.float32 and bool(torch.isfinite(result).all())
    assert float(torch.linalg.norm(result.double() - oracle) / torch.linalg.norm(oracle)) < 1e-6
    with torch.inference_mode():
        result.zero_()
    assert torch.count_nonzero(state.snapshot()) > 0


def test_outer_sum_preserves_small_contributions_and_cancellation():
    state = Accumulator(8, device="cpu")
    large = torch.full((1, 8), 10000.0)
    small = torch.full((128, 8), 1 / 16)
    small[:, 1::2].neg_()
    state.add(large)
    legacy = large.T @ large
    for _ in range(2048):
        state.add(small)
        legacy.addmm_(small.T, small)
    oracle = large.double().T @ large.double() + 2048 * (small.double().T @ small.double())
    result = state.snapshot()
    assert state.count == 262145 and torch.equal(result, oracle.float())
    assert float(torch.linalg.norm(legacy.double() - oracle) / torch.linalg.norm(oracle)) > 1e-6


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("direction", [-1, 0, 1])
def test_one_input_step_around_fp32_storage_half_ulp(dtype, direction):
    value = torch.tensor(2**-12, dtype=dtype)
    if direction:
        value = torch.nextafter(value, torch.tensor(float("inf") * direction, dtype=dtype))
    rows = torch.stack((torch.ones((), dtype=dtype), value)).reshape(2, 1)
    state = Accumulator(1, device="cpu")
    state.add(rows)
    oracle = (rows.double().T @ rows.double()).float()
    assert torch.equal(state.snapshot().view(torch.int32), oracle.view(torch.int32))
    expected = (
        torch.nextafter(torch.tensor(1.0), torch.tensor(float("inf")))
        if direction > 0
        else torch.tensor(1.0)
    )
    assert state.snapshot().item() == expected.item()


def test_signed_zero_and_invalid_rows_do_not_change_count():
    state = Accumulator(4, device="cpu")
    for bad in (
        torch.empty(0, 4),
        torch.ones(2, 3),
        torch.ones(2, 4, dtype=torch.int64),
        torch.full((2, 4), float("nan")),
    ):
        with pytest.raises(ValueError):
            state.add(bad)
        assert state.count == 0 and torch.count_nonzero(state.snapshot()) == 0
    rows = torch.tensor([[0.0, -0.0, 1.0, -1.0], [-0.0, 0.0, -1.0, 1.0]])
    state.add(rows)
    assert torch.equal(
        state.snapshot().view(torch.int32),
        (rows.double().T @ rows.double()).float().view(torch.int32),
    )


def test_failed_update_poison_is_explicit():
    state = Accumulator(2, device="cpu")
    with pytest.raises(ValueError, match="nonfinite FP32"):
        state.add(torch.full((2, 2), 1e30))
    assert state.count == 0
    with pytest.raises(RuntimeError, match="failed partial"):
        state.snapshot()
    with pytest.raises(RuntimeError, match="failed partial"):
        state.add(torch.ones(2, 2))


@pytest.mark.parametrize(
    "width,max_rows", [(0, 128), (True, 128), (8, 0), (8, 129), (8, True)]
)
def test_invalid_geometry_and_product_bounds(width, max_rows):
    with pytest.raises(ValueError):
        Accumulator(width, device="cpu", max_rows=max_rows)



def test_fail_stop_matches_standard_and_reads_one_status(monkeypatch):
    rows = torch.randn(301, 16, generator=torch.Generator().manual_seed(67))
    reference = Accumulator(16, device="cpu")
    reference.add(rows)
    state = Accumulator(16, device="cpu", fail_stop=True)
    with monkeypatch.context() as patch:
        original = torch.Tensor.item
        transfers = []
        def item(tensor):
            transfers.append(tensor.numel())
            return original(tensor)
        def extra(*args):
            raise AssertionError("unexpected host observation inside fail-stop update")
        patch.setattr(torch.Tensor, "item", item)
        patch.setattr(torch.Tensor, "__bool__", extra)
        patch.setattr(torch.Tensor, "tolist", extra)
        state.add(rows)
        assert transfers == [1]
    assert torch.equal(state.snapshot().view(torch.int32), reference.snapshot().view(torch.int32))
    rows[-1, -1] = float("nan")
    with pytest.raises(ValueError, match="nonfinite FP32"):
        state.add(rows)
    with pytest.raises(RuntimeError, match="failed partial"):
        state.snapshot()


cuda = pytest.mark.skipif(not torch.cuda.is_available() or module.triton is None,
                          reason="the fused k128 kernel needs CUDA and Triton")


def _rows(count, width, dtype, seed, spread=6):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    value = torch.randn((count, width), generator=generator)
    value *= torch.exp2(torch.randint(-spread, spread + 1, (count, width), generator=generator).float())
    return value.to(dtype).cuda()


def _bits(accumulator):
    return accumulator.snapshot().view(torch.int32)


@pytest.fixture
def ieee_fp32():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous


@cuda
@pytest.mark.parametrize("width,dtype,counts,max_rows", [
    (4096, torch.bfloat16, [4096, 1000, 1], 128),
    (2048, torch.float32, [2048, 2048, 37], 128),
    (1536, torch.bfloat16, [129, 128, 127, 3000], 128),
    (1000, torch.float32, [300, 5], 128),
    (100, torch.float16, [1, 2, 3, 500], 128),
    (17, torch.float32, [256, 1], 128),
    (333, torch.bfloat16, [700, 99], 100),
    (64, torch.float32, [50, 7], 1),
    (512, torch.bfloat16, [2048, 6, 133, 1], 128),
    (2048, torch.float32, [2048, 5, 6, 7, 2054, 1], 128),
])
def test_fused_kernel_is_bit_identical_to_cublas_products(ieee_fp32, width, dtype, counts, max_rows):
    chunks = [_rows(n, width, dtype, seed=width + i) for i, n in enumerate(counts)]
    fused = Accumulator(width, device="cuda", max_rows=max_rows, fail_stop=True)
    reference = Accumulator(width, device="cuda", max_rows=max_rows, fail_stop=True, kernel="torch")
    for chunk in chunks:
        assert fused.add(chunk) == reference.add(chunk) == len(chunk)
    assert fused.count == reference.count == sum(counts)
    assert torch.equal(_bits(fused), _bits(reference))
    if width >= 1536:
        # cuBLAS SIMT SGEMM full products are sequential FMA chains on SM80+.
        assert fused.kernel == "fused"
    # Strided views and host rows. cuBLAS picks its kernel from the operand
    # layout too, so the reference sees the same layout.
    for layout in (lambda chunk: torch.stack((chunk, chunk), dim=-1)[..., 0], torch.Tensor.cpu,
                   lambda chunk: chunk.T.contiguous().T,
                   lambda chunk: chunk.cpu().T.contiguous().T):
        laid = Accumulator(width, device="cuda", max_rows=max_rows, fail_stop=True)
        expected = Accumulator(width, device="cuda", max_rows=max_rows, fail_stop=True, kernel="torch")
        for chunk in chunks:
            laid.add(layout(chunk))
            expected.add(layout(chunk))
        assert torch.equal(_bits(laid), _bits(expected))


@cuda
def test_a_deferred_status_changes_no_byte_and_is_read_once(ieee_fp32, monkeypatch):
    chunks = [_rows(count, 2048, torch.bfloat16, seed=count) for count in (2048, 2048, 133, 1024, 1)]
    deferred = Accumulator(2048, device="cuda", fail_stop=True, kernel="fused", defer_status=True)
    direct = Accumulator(2048, device="cuda", fail_stop=True, kernel="fused")
    for chunk in chunks:
        assert deferred.add(chunk) == direct.add(chunk)
    assert deferred.count == direct.count and torch.equal(_bits(deferred), _bits(direct))
    trusted = module._trusted_rows(2048, torch.device("cuda", 0), 128)
    with monkeypatch.context() as patch:
        original, transfers = torch.Tensor.item, []
        patch.setattr(torch.Tensor, "item", lambda tensor: (transfers.append(1), original(tensor))[1])
        state = Accumulator(2048, device="cuda:0", fail_stop=True, kernel="fused", defer_status=True)
        for _ in range(3):
            state.add(chunks[0])
        assert transfers == []
        state.snapshot()
        assert len(transfers) == 1
    assert 128 in trusted


@cuda
def test_a_deferred_status_lets_no_nonfinite_hessian_out(ieee_fp32):
    state = Accumulator(2048, device="cuda", fail_stop=True, kernel="fused", defer_status=True)
    rows = _rows(256, 2048, torch.float32, seed=3)
    bad = rows.clone()
    bad[150, 2] = float("nan")
    for chunk in (rows, bad, rows):
        state.add(chunk)
    with pytest.raises(ValueError, match="nonfinite FP32"):
        state.snapshot()
    with pytest.raises(RuntimeError, match="failed partial"):
        state.add(rows)


def test_a_deferred_status_needs_fail_stop_and_leaves_the_exact_path_as_it_is():
    with pytest.raises(ValueError, match="deferred status"):
        Accumulator(8, device="cpu", defer_status=True)
    state = Accumulator(8, device="cpu", fail_stop=True, defer_status=True)
    reference, x = Accumulator(8, device="cpu", fail_stop=True), torch.randn(301, 8)
    state.add(x), reference.add(x)
    assert torch.equal(state.snapshot(), reference.snapshot())
    with pytest.raises(ValueError, match="nonfinite FP32"):
        state.add(torch.full((2, 8), float("nan")))


@cuda
def test_fused_snapshot_is_symmetric_and_zero_rows_match(ieee_fp32):
    assert torch.equal(Accumulator(2048, device="cuda", kernel="fused").snapshot(),
                       Accumulator(2048, device="cuda", kernel="torch").snapshot())
    state = Accumulator(2048, device="cuda", kernel="fused")
    state.add(_rows(300, 2048, torch.float32, seed=5))
    result = state.snapshot()
    assert torch.equal(result, result.T)
    with torch.inference_mode():
        result.zero_()
    assert torch.count_nonzero(state.snapshot()) > 0


@cuda
def test_auto_kernel_self_checks_and_falls_back(ieee_fp32, monkeypatch):
    width = 2048
    module._SELF_CHECK.pop((torch.device("cuda", 0), width, 128), None)
    state = Accumulator(width, device="cuda:0")
    state.add(_rows(10, width, torch.float32, seed=1))
    assert state.kernel == "fused"

    launch = module._launch_fused

    def skewed(rows, total, status, max_rows, **kw):
        launch(rows, total, status, max_rows, **kw)
        total[0, 1] = 2 * total[0, 1] + 1

    monkeypatch.setattr(module, "_launch_fused", skewed)
    module._SELF_CHECK.pop((torch.device("cuda", 0), width, 128), None)
    with pytest.warns(RuntimeWarning, match="differs from cuBLAS"):
        fallback = Accumulator(width, device="cuda:0")
        fallback.add(_rows(10, width, torch.float32, seed=1))
    assert fallback.kernel == "torch"
    module._SELF_CHECK.pop((torch.device("cuda", 0), width, 128), None)


@cuda
def test_fused_nonfinite_products_poison_with_one_status(ieee_fp32, monkeypatch):
    module._trusted_rows(2048, torch.device("cuda", 0), 128)
    state = Accumulator(2048, device="cuda:0", fail_stop=True, kernel="fused")
    rows = _rows(200, 2048, torch.float32, seed=3)
    with monkeypatch.context() as patch:
        original = torch.Tensor.item
        transfers = []

        def item(tensor):
            transfers.append(tensor.numel())
            return original(tensor)

        patch.setattr(torch.Tensor, "item", item)
        state.add(rows)
        assert transfers == [1]
    rows[150, 2] = float("nan")
    with pytest.raises(ValueError, match="nonfinite FP32"):
        state.add(rows)
    assert state.count == 200
    with pytest.raises(RuntimeError, match="failed partial"):
        state.snapshot()
    overflow = Accumulator(2048, device="cuda", kernel="fused")
    with pytest.raises(ValueError, match="nonfinite FP32"):
        overflow.add(torch.full((2, 2048), 1e30, device="cuda"))
    assert overflow.count == 0
    with pytest.raises(ValueError, match="nonempty and finite"):
        Accumulator(2048, device="cuda", kernel="fused").add(torch.full((2, 2048), float("inf"), device="cuda"))


def test_fused_kernel_requires_cuda():
    with pytest.raises(ValueError, match="CUDA and Triton"):
        Accumulator(8, device="cpu", kernel="fused")
    with pytest.raises(ValueError, match="kernel must be"):
        Accumulator(8, device="cpu", kernel="other")
    assert Accumulator(8, device="cpu").kernel == "torch"


@cuda
def test_unqualified_layout_leaves_fused_exactly(ieee_fp32):
    width = 2048
    chunks = [_rows(n, width, torch.bfloat16, seed=40 + i) for i, n in enumerate([300, 129, 200])]
    layouts = [lambda c: c, lambda c: c.T.contiguous().T, lambda c: c]
    state = Accumulator(width, device="cuda", fail_stop=True)
    reference = Accumulator(width, device="cuda", fail_stop=True, kernel="torch")
    kernels = []
    for chunk, layout in zip(chunks, layouts):
        state.add(layout(chunk))
        reference.add(layout(chunk))
        kernels.append(state.kernel)
    assert kernels == ["fused", "torch", "torch"]
    assert torch.equal(_bits(state), _bits(reference))
    # The transition leaves the exact FP64 sum, lower triangle included.
    assert torch.equal(state._sum.view(torch.int64), reference._sum.view(torch.int64))


@cuda
def test_mirror_in_place_matches_the_full_mirror():
    for width in (1, 1000, 2500):
        matrix = torch.randn((width, width), dtype=torch.float64, device="cuda")
        expected = module._mirror_upper(matrix)
        module._mirror_upper_in_place(matrix, block=384)
        assert torch.equal(matrix.view(torch.int64), expected.view(torch.int64))


@cuda
def test_first_unqualified_add_skips_the_self_check(ieee_fp32, monkeypatch):
    def refuse(*args):
        raise AssertionError("no self check for a zero sum")

    monkeypatch.setattr(module, "_trusted_rows", refuse)
    rows = _rows(300, 2048, torch.bfloat16, seed=21).T.contiguous().T
    state = Accumulator(2048, device="cuda", fail_stop=True)
    state.add(rows)
    reference = Accumulator(2048, device="cuda", fail_stop=True, kernel="torch")
    reference.add(rows)
    assert state.kernel == "torch"
    assert torch.equal(state._sum.view(torch.int64), reference._sum.view(torch.int64))


@cuda
def test_asymmetric_tail_product_keeps_the_exact_sum(ieee_fp32, monkeypatch):
    width = 2048
    trusted = module._trusted_rows(width, torch.device("cuda", 0), 128)
    tail = next((count for count in range(1, 128) if count not in trusted), None)
    if tail is None:
        pytest.skip("every tail row count is fused on this device")
    rows = _rows(128 + tail, width, torch.bfloat16, seed=22)
    product = module._cublas_product

    def skewed(value, device):
        result = product(value, device)
        result[0, 1] = 2 * result[0, 1] + 1
        return result

    monkeypatch.setattr(module, "_cublas_product", skewed)
    state = Accumulator(width, device="cuda:0", fail_stop=True)
    state.add(rows)
    head = rows[:128].float()
    expected = torch.zeros((width, width), dtype=torch.float64, device="cuda")
    expected.add_(torch.mm(head.T, head))
    expected.add_(skewed(rows[128:], torch.device("cuda", 0)))
    assert state.kernel == "torch"
    assert torch.equal(state._sum.view(torch.int64), expected.view(torch.int64))


@cuda
def test_asymmetric_cublas_product_disqualifies_the_width(ieee_fp32, monkeypatch):
    width, key = 1024, (torch.device("cuda", 0), 1024, 128)
    product = module._cublas_product

    def skewed(rows, device):
        value = product(rows, device)
        if len(rows) == 7:
            value[0, 1] = 2 * value[0, 1] + 1
        return value

    monkeypatch.setattr(module, "_cublas_product", skewed)
    module._SELF_CHECK.pop(key, None)
    try:
        with pytest.warns(RuntimeWarning, match="differs from cuBLAS"):
            assert module._trusted_rows(width, torch.device("cuda", 0), 128) == frozenset()
        state = Accumulator(width, device="cuda:0")
        state.add(_rows(135, width, torch.float32, seed=9))
        assert state.kernel == "torch"
    finally:
        module._SELF_CHECK.pop(key, None)


@cuda
def test_self_check_failure_keeps_the_exact_path(ieee_fp32, monkeypatch):
    width, key = 1088, (torch.device("cuda", 0), 1088, 128)

    def broken(*args, **kwargs):
        raise RuntimeError("out of resources")

    monkeypatch.setattr(module, "_launch_fused", broken)
    module._SELF_CHECK.pop(key, None)
    try:
        rows = _rows(300, width, torch.bfloat16, seed=11)
        with pytest.warns(RuntimeWarning, match="unavailable"):
            state = Accumulator(width, device="cuda:0")
            state.add(rows)
        reference = Accumulator(width, device="cuda:0", kernel="torch")
        reference.add(rows)
        assert state.kernel == "torch" and torch.equal(_bits(state), _bits(reference))
    finally:
        module._SELF_CHECK.pop(key, None)


@cuda
def test_host_rows_are_staged_in_product_aligned_pieces(ieee_fp32, monkeypatch):
    width = 2048
    rows = _rows(1000, width, torch.bfloat16, seed=12).cpu()
    launches = []
    launch = module._launch_fused

    def counted(piece, *args, **kwargs):
        launches.append((piece.device.type, len(piece)))
        return launch(piece, *args, **kwargs)

    module._trusted_rows(width, torch.device("cuda", 0), 128)
    monkeypatch.setattr(module, "_STAGE_BYTES", 300 * width * 2)
    monkeypatch.setattr(module, "_launch_fused", counted)
    state = Accumulator(width, device="cuda:0", fail_stop=True)
    state.add(rows)
    reference = Accumulator(width, device="cuda:0", fail_stop=True, kernel="torch")
    reference.add(rows)
    assert all(kind == "cuda" for kind, _ in launches)
    assert [n for _, n in launches][:-1] == [256] * (len(launches) - 1)
    assert sum(n for _, n in launches) in (1000, 896)
    assert torch.equal(_bits(state), _bits(reference))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2 or module.triton is None,
                    reason="needs two CUDA devices")
def test_fused_kernel_on_a_non_current_device(ieee_fp32):
    width = 2048
    rows = _rows(300, width, torch.bfloat16, seed=13).to("cuda:1")
    with torch.cuda.device(0):
        state = Accumulator(width, device="cuda:1", fail_stop=True)
        state.add(rows)
        reference = Accumulator(width, device="cuda:1", fail_stop=True, kernel="torch")
        reference.add(rows)
        assert state.kernel == "fused"
        assert torch.equal(_bits(state), _bits(reference))
