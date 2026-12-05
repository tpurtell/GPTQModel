# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Exercise native EXL3 launches in a child so a runtime abort is a test failure."""

import struct
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import pytest
import torch


def _codebook(codebook):
    states = torch.arange(65536, dtype=torch.int64)
    if codebook == "mul1":
        raw = (states * 0x83DCD12D) & 0xFFFFFFFF
        byte_sum = sum((raw >> shift) & 255 for shift in (0, 8, 16, 24))
        accumulator = (byte_sum + 0x6400).to(torch.int16).view(torch.float16).double()
        scale = struct.unpack("<e", struct.pack("<H", 0x1EEE))[0]
        bias = struct.unpack("<e", struct.pack("<H", 0xC931))[0]
        return (accumulator * scale + bias).half().float()
    raw = states * (89226354 if codebook == "3inst" else 0xCBAC1FED)
    if codebook == "3inst":
        raw += 64248484
    raw = (raw & 0x8FFF8FFF) ^ 0x3B603B60
    halves = torch.stack((raw & 65535, (raw >> 16) & 65535), dim=-1)
    return halves.to(torch.int16).view(torch.float16).double().sum(-1).half().float()


def _bitrev5(value: int) -> int:
    return int(f"{value:05b}"[::-1], 2)


def _torch_oracle(source, bits, codebook, *, fp16_acc: bool = False):
    """Independent arithmetic for native Viterbi search with FP16 cost storage.

    Select the tail-biting anchor from the final cost buffer (step i=255) and
    preserve the exact 1024-thread warp+block shuffle tie order across all
    bitrates K=1..8; neither is changed by the compact LDS layout.

    When ``fp16_acc`` is True (CUDA SM >= 8.0 native half2 path), transition
    differences and squared-error FMAs follow IEEE-754 half rounding
    (``rn_f16(d - w)`` followed by ``rn_f16(dh * dh + inc)``). When False
    (FP32-cost path: CUDA forced-FP32 fallback build ``EXL3_VITERBI_FP16_COST=0``,
    pre-Ampere CUDA, or HIP/ROCm), transition costs accumulate in FP32 before
    storing to FP16.
    """
    weights = source.cpu().half().float()
    count = len(weights)
    edges = 65536 >> bits
    states = torch.arange(65536).reshape(1 << bits, edges)
    incoming = states >> bits
    lut = _codebook(codebook)
    decoded = lut[states]
    history = torch.empty((count, 256, edges), dtype=torch.int16)

    def forward(roll, fixed=None):
        costs = None
        for step in range(256):
            ri = (step + roll) % 256
            if fp16_acc:
                delta = (decoded[None].double() - weights[:, ri, None, None].double()).half().double()
                candidates = delta * delta
                if costs is not None:
                    candidates = (candidates + costs[:, incoming].double()).half()
                else:
                    candidates = candidates.half()
                    if fixed is not None:
                        candidates.masked_fill_(incoming[None] != fixed[:, None, None], torch.inf)
                best, symbols = candidates.float().min(dim=1)
                costs = best.half()
            else:
                delta = (decoded[None] - weights[:, ri, None, None]).double()
                candidates = delta * delta
                if costs is not None:
                    candidates += costs[:, incoming].double()
                elif fixed is not None:
                    candidates.masked_fill_(incoming[None] != fixed[:, None, None], torch.inf)
                best, symbols = candidates.float().min(dim=1)
                costs = best.half()
            history[:, ri] = incoming.gather(0, symbols).to(torch.int16)
        return costs

    final_costs = forward(128)
    # Match argmin_tie_key(e) = (bitrev5((e >> 5) & 31) << 11) | (bitrev5(e & 31) << 6) | (e >> 10)
    edge_order = torch.tensor(
        sorted(
            range(edges),
            key=lambda e: (_bitrev5((e >> 5) & 31) << 11) | (_bitrev5(e & 31) << 6) | (e >> 10),
        ),
        dtype=torch.long,
    )
    edge = edge_order[final_costs[:, edge_order].float().argmin(dim=1)]
    for step in range(255, -1, -1):
        ri = (step + 128) % 256
        edge = history[:, ri].gather(1, edge[:, None]).squeeze(1).long()
        if ri == 0:
            break
    initial = edge
    forward(0, initial)
    indices = torch.empty_like(weights, dtype=torch.int64)
    for ri in range(255, -1, -1):
        previous = history[:, ri].gather(1, edge[:, None]).squeeze(1).long()
        indices[:, ri] = (previous << bits) | edge
        edge = previous
    return lut[indices], indices.to(torch.int16)


def _uses_native_fp16_cost_acc() -> bool:
    if torch.version.hip is not None:
        return False
    major, _minor = torch.cuda.get_device_capability(0)
    return major >= 8


def _native_checks(codebook):
    from gptqmodel.exllamav3.ext import exllamav3_ext

    torch.set_num_threads(2)
    props = torch.cuda.get_device_properties(0)
    limit = getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    fp16_acc = _uses_native_fp16_cost_acc()
    lut = _codebook(codebook)
    # FP16 conversion midpoint and its FP32 neighbors, signed zero, codebook
    # endpoints, and an exact codebook-distance tie with its FP16 neighbors.
    midpoint = torch.tensor(1.0 + 2**-11)
    candidates = lut.reshape(4, -1)
    for left, right in combinations(range(4), 2):
        mid = (candidates[left] + candidates[right]) / 2
        distance = (candidates - mid).abs()
        tied = (
            (mid.half().float() == mid)
            & (candidates[left] != candidates[right])
            & (distance[left] == distance.min(dim=0).values)
        )
        if tied.any():
            tie = mid[tied][0].half()
            break
    else:
        raise AssertionError(f"no representable codebook tie for {codebook}")
    values = torch.stack(
        [
            torch.nextafter(midpoint, torch.tensor(-torch.inf)),
            midpoint,
            torch.nextafter(midpoint, torch.tensor(torch.inf)),
            torch.nextafter(tie, torch.tensor(-torch.inf, dtype=torch.float16)).float(),
            tie.float(),
            torch.nextafter(tie, torch.tensor(torch.inf, dtype=torch.float16)).float(),
            torch.tensor(-0.0),
            torch.tensor(0.0),
            lut.min(),
            lut.max(),
        ]
    )
    source = torch.randn((2, 256), generator=torch.Generator().manual_seed(3528))
    source[1] = values.repeat(26)[:256]
    source = source.cuda()

    def launch(bits, slots, compact_edges=False):
        edges = 65536 >> bits
        output = torch.full_like(source, 123.0)
        indices = torch.full_like(source, -123, dtype=torch.int16)
        costs = torch.empty((slots, 2, edges), device="cuda", dtype=torch.float16)
        if compact_edges:
            row_bytes = (edges >> 1) if bits <= 4 else edges
            history = torch.empty((slots, 256, row_bytes), device="cuda", dtype=torch.uint8)
        else:
            history = torch.empty((slots, 256, edges), device="cuda", dtype=torch.int16)
        split_k_scratch = (1024 * 5) if bits >= 7 else 0
        required = 4 * edges + 704 + split_k_scratch
        if bits == 2 and 65536 <= limit < required:
            required = 65536
        if required > limit:
            with pytest.raises(RuntimeError, match=f"needs {required} B.*K={bits}.*{limit} B"):
                exllamav3_ext.quantize_tiles(
                    source,
                    output,
                    indices,
                    costs,
                    history,
                    bits,
                    codebook == "mcg",
                    codebook == "mul1",
                )
            torch.cuda.synchronize()
            assert torch.all(output == 123)
            assert torch.all(indices == -123)
            return None
        exllamav3_ext.quantize_tiles(
            source,
            output,
            indices,
            costs,
            history,
            bits,
            codebook == "mcg",
            codebook == "mul1",
        )
        torch.cuda.synchronize()
        return output.cpu(), indices.cpu()

    # Exercise K=1 first so devices with < 131776 B opt-in SMEM (RDNA4/Ada/SM120)
    # verify clean rejection before any supported call in the same process, while
    # devices with >= 131776 B (e.g. A100/H100) validate K=1 against the Torch oracle.
    k1_required = 4 * (65536 >> 1) + 704
    if k1_required > limit:
        assert launch(1, 1) is None
    else:
        expected_k1 = _torch_oracle(source, 1, codebook, fp16_acc=fp16_acc)
        for compact_edges in (False, True):
            for slots in (1, 2, 1):
                actual_k1 = launch(1, slots, compact_edges=compact_edges)
                assert actual_k1 is not None
                for result, reference in zip(actual_k1, expected_k1):
                    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    for bits in (2, 3, 4, 5, 6, 7, 8):
        expected = _torch_oracle(source, bits, codebook, fp16_acc=fp16_acc)
        for compact_edges in (False, True):
            for slots in (1, 2, 1):
                actual = launch(bits, slots, compact_edges=compact_edges)
                if actual is not None:
                    for result, reference in zip(actual, expected):
                        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        # Also verify parity against the FP32 Torch oracle when running in SM80+ half2 mode:
        # finite decoded outputs and NMSE within 1% relative of FP32 search.
        if fp16_acc and bits in (2, 3, 4, 6, 8):
            ref_fp32_out, _ = _torch_oracle(source, bits, codebook, fp16_acc=False)
            src_cpu = source.cpu().double()
            ref_nmse = (ref_fp32_out.double() - src_cpu).square().sum().item() / src_cpu.square().sum().item()
            act_nmse = (expected[0].double() - src_cpu).square().sum().item() / src_cpu.square().sum().item()
            assert torch.isfinite(expected[0]).all()
            assert act_nmse <= ref_nmse * 1.02 + 1e-6, (bits, codebook, act_nmse, ref_nmse)


@pytest.mark.parametrize("codebook", ["3inst", "mcg", "mul1"])
def test_native_quantize_tiles_memory_layout(codebook):
    if not torch.cuda.is_available():
        pytest.skip("EXL3 native quantization requires CUDA/HIP")
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), codebook],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("codebook", ["3inst", "mcg", "mul1"])
def test_native_quantize_tiles_k1_torch_oracle(codebook):
    """Validate K=1 against the independent Torch oracle on devices with >= 131776 B SMEM."""
    if not torch.cuda.is_available():
        pytest.skip("EXL3 native quantization requires CUDA/HIP")
    props = torch.cuda.get_device_properties(0)
    limit = getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)
    k1_required = 4 * (65536 >> 1) + 704
    if limit < k1_required:
        pytest.skip(f"K=1 requires {k1_required} B opt-in shared memory; device supports {limit} B")

    from gptqmodel.exllamav3.ext import exllamav3_ext

    fp16_acc = _uses_native_fp16_cost_acc()
    source = torch.randn((2, 256), generator=torch.Generator().manual_seed(3528)).cuda()
    expected_out, expected_idx = _torch_oracle(source, 1, codebook, fp16_acc=fp16_acc)

    edges = 65536 >> 1
    row_bytes = edges >> 1
    for compact_edges in (False, True):
        for slots in (1, 2):
            output = torch.empty_like(source)
            indices = torch.empty_like(source, dtype=torch.int16)
            costs = torch.empty((slots, 2, edges), device="cuda", dtype=torch.float16)
            history = (
                torch.empty((slots, 256, row_bytes), device="cuda", dtype=torch.uint8)
                if compact_edges
                else torch.empty((slots, 256, edges), device="cuda", dtype=torch.int16)
            )
            exllamav3_ext.quantize_tiles(
                source, output, indices, costs, history, 1, codebook == "mcg", codebook == "mul1"
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(output.cpu(), expected_out, rtol=0, atol=0)
            torch.testing.assert_close(indices.cpu(), expected_idx, rtol=0, atol=0)


if __name__ == "__main__":
    _native_checks(sys.argv[1])
