# SPDX-License-Identifier: Apache-2.0
"""Accurate bounded FP32 XTX products with an FP64 running sum.

The quantizer still receives ordinary FP32 raw covariance. Native activations,
row order, sample counts, damping, Hadamard transforms and factorization are
unchanged. Keeping the outer sum in FP64 avoids losing small contributions
when a full calibration stream contains thousands of bounded products.

Contract, per ``add`` call: its rows split into consecutive products of at
most ``max_rows`` rows, counted from the first row of that call. Each product
is the FP32 ``X_b^T X_b`` that cuBLAS SGEMM returns (TF32 off): every element
is a sequential FP32 FMA chain over the product's rows, in row order, starting
from zero. The FP64 sum adds the products one at a time, in order, as exact
FP32 to FP64 conversions. Snapshots round the FP64 sum to FP32.

On CUDA the fused kernel computes the same FMA chains itself, keeps each FP64
output tile in registers across all products of one call, and touches only the
upper triangle (every product is exactly symmetric, since each FMA term is a
commutative product). The FP64 sum is therefore read and written once per call
instead of once per product, and the FP32 products are never stored. A
per-device, per-width self check compares it bit for bit with the cuBLAS path
before first use and falls back to cuBLAS on any difference.
"""
from __future__ import annotations

import os
import warnings

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only installs
    triton = None


HESSIAN_ACCUMULATION_CONTRACT = "fp32-products-k128-fp64-sum-fp32-storage-v1"

# kernel = "auto" uses the fused kernel on CUDA once the self check passes.
KERNELS = ("auto", "fused", "torch")


if triton is not None:
    @triton.jit
    def _fused_upper_kernel(x_ptr, stride_row, stride_col, sum_ptr, status_ptr, tile_ptr,
                            width, rows,
                            PRODUCT_ROWS: tl.constexpr, PADDED_ROWS: tl.constexpr,
                            BLOCK: tl.constexpr, BLOCK_K: tl.constexpr):
        pid = tl.program_id(0)
        tile_m = tl.load(tile_ptr + 2 * pid)
        tile_n = tl.load(tile_ptr + 2 * pid + 1)
        cols_m = tile_m * BLOCK + tl.arange(0, BLOCK)
        cols_n = tile_n * BLOCK + tl.arange(0, BLOCK)
        valid_m = cols_m < width
        valid_n = cols_n < width
        offsets = cols_m[:, None].to(tl.int64) * width + cols_n[None, :]
        valid = valid_m[:, None] & valid_n[None, :]
        total = tl.load(sum_ptr + offsets, mask=valid, other=0.0)
        steps = tl.arange(0, BLOCK_K)
        left_cols = cols_m[:, None].to(tl.int64) * stride_col
        right_cols = cols_n[None, :].to(tl.int64) * stride_col
        for start in range(0, rows, PRODUCT_ROWS):
            end = tl.minimum(start + PRODUCT_ROWS, rows)
            product = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
            # Rows past the product are zero: fma(0, 0, acc) == acc, so the
            # FMA chain is the product's own rows in order.
            for k in tl.range(0, PADDED_ROWS, BLOCK_K):
                index = start + k + steps
                live = index < end
                row = index.to(tl.int64) * stride_row
                left = tl.load(x_ptr + row[None, :] + left_cols,
                               mask=valid_m[:, None] & live[None, :], other=0.0).to(tl.float32)
                right = tl.load(x_ptr + row[:, None] + right_cols,
                                mask=live[:, None] & valid_n[None, :], other=0.0).to(tl.float32)
                product = tl.dot(left, right, product, input_precision="ieee")
            total += product.to(tl.float64)
        tl.store(sum_ptr + offsets, total, mask=valid)
        # A nonfinite product always leaves a nonfinite FP64 total, and finite
        # FP32 products cannot overflow the FP64 sum.
        bad = ((total != total) | (tl.abs(total) == float("inf"))) & valid
        if tl.max(bad.to(tl.int32)) > 0:
            tl.atomic_or(status_ptr, 1)


_TILES: dict = {}
_SELF_CHECK: dict = {}


def _fused_block(width: int, device: torch.device) -> int:
    count = torch.cuda.get_device_properties(device).multi_processor_count
    for block in (64, 32):
        tiles = -(-width // block)
        if tiles * (tiles + 1) // 2 >= 2 * count:
            return block
    return 16


def _tiles(width: int, block: int, device: torch.device) -> torch.Tensor:
    key = (device, width, block)
    if key not in _TILES:
        count = -(-width // block)
        pairs = [(m, n) for m in range(count) for n in range(m, count)]
        _TILES[key] = torch.tensor(pairs, dtype=torch.int32, device=device).reshape(-1)
    return _TILES[key]


def _launch_fused(rows: torch.Tensor, total: torch.Tensor, status: torch.Tensor, max_rows: int,
                  *, block: int | None = None, block_k: int = 16, num_warps: int = 4,
                  num_stages: int = 2):
    width = total.shape[0]
    block = block or _fused_block(width, total.device)
    tiles = _tiles(width, block, total.device)
    padded = -(-max_rows // block_k) * block_k
    _fused_upper_kernel[(len(tiles) // 2,)](
        rows, rows.stride(0), rows.stride(1), total, status, tiles, width, len(rows),
        PRODUCT_ROWS=max_rows, PADDED_ROWS=padded, BLOCK=block, BLOCK_K=block_k,
        num_warps=num_warps, num_stages=num_stages)


def _mirror_upper(matrix: torch.Tensor) -> torch.Tensor:
    upper = torch.ones(matrix.shape, dtype=torch.bool, device=matrix.device).triu_()
    return torch.where(upper, matrix, matrix.T)


def _self_check(width: int, device: torch.device, max_rows: int) -> bool:
    """Bit-compare the fused kernel with cuBLAS products at this width."""
    key = (device, width, max_rows)
    if key in _SELF_CHECK:
        return _SELF_CHECK[key]
    generator = torch.Generator(device="cpu").manual_seed(width * 131 + max_rows)
    # Full products, a partial tail, and a lone row, with scattered exponents.
    shape = (2 * max_rows + max(1, max_rows // 3) + 1, width)
    rows = torch.randn(shape, generator=generator) * torch.exp2(
        torch.randint(-6, 7, shape, generator=generator).float())
    rows = rows.to(device)
    reference = torch.zeros((width, width), dtype=torch.float64, device=device)
    for chunk in (rows[:-1], rows[-1:]):
        for start in range(0, len(chunk), max_rows):
            value = chunk[start:start + max_rows]
            reference.add_(torch.mm(value.T, value))
    fused = torch.zeros_like(reference)
    status = torch.zeros((), dtype=torch.int32, device=device)
    _launch_fused(rows[:-1], fused, status, max_rows)
    _launch_fused(rows[-1:], fused, status, max_rows)
    same = (not status.item() and torch.equal(
        _mirror_upper(fused).view(torch.int64), reference.view(torch.int64)))
    if not same:
        warnings.warn(f"fused k128 Hessian kernel differs from cuBLAS at width {width} on {device}; "
                      "using the cuBLAS product path", RuntimeWarning, stacklevel=3)
    _SELF_CHECK[key] = same
    return same


class BoundedHessianAccumulator:
    def __init__(self, width: int, *, device="cuda:0", max_rows: int = 128,
                 fail_stop: bool = False, kernel: str = "auto"):
        if type(width) is not int or width <= 0:
            raise ValueError("Hessian width must be a positive integer")
        if type(max_rows) is not int or not 1 <= max_rows <= 128:
            raise ValueError("Hessian products require 1..128 actual rows")
        if kernel not in KERNELS:
            raise ValueError(f"Hessian kernel must be one of {KERNELS}")
        self.width, self.max_rows = width, max_rows
        self.fail_stop = fail_stop
        self._sum = torch.zeros((width, width), device=device, dtype=torch.float64)
        self.count = 0
        self._failed = False
        self._fused = None if kernel == "auto" else kernel == "fused"
        if self._fused and (self.device.type != "cuda" or triton is None):
            raise ValueError("the fused Hessian kernel requires CUDA and Triton")
        if self._fused is None and (self.device.type != "cuda" or triton is None
                                    or os.environ.get("GPTQMODEL_EXL3_HESSIAN_KERNEL") == "torch"):
            self._fused = False
        self._status = None

    @property
    def device(self):
        return self._sum.device

    @property
    def kernel(self) -> str:
        return "fused" if self._fused else "torch"

    @torch.inference_mode()
    def add(self, inputs: torch.Tensor) -> int:
        if self._failed:
            raise RuntimeError("cannot reuse a Hessian after a failed partial update")
        if (not isinstance(inputs, torch.Tensor) or inputs.ndim < 2
                or inputs.shape[-1] != self.width
                or inputs.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise ValueError("Hessian inputs require native FP16/BF16/FP32 rows of the declared width")
        rows = inputs.reshape(-1, self.width)
        # Every input contributes its square to a diagonal product. In
        # fail-stop mode a nonfinite observation therefore fails the product
        # check below and poisons the update. Other callers can correct a
        # bad observation and retry, so validate before touching their sum.
        if not len(rows) or (not self.fail_stop and not bool(torch.isfinite(rows).all())):
            raise ValueError("Hessian observations must be nonempty and finite")
        if self.device.type == "cuda" and (torch.backends.cuda.matmul.allow_tf32
                or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"):
            raise ValueError("Hessian products require IEEE FP32 matmul with TF32 disabled")
        if self._fused is None:
            self._fused = _self_check(self.width, self.device, self.max_rows)
        try:
            if self._fused:
                self._add_fused(rows)
            else:
                self._add_products(rows)
        except BaseException:
            self._failed = True
            raise
        self.count += len(rows)
        return len(rows)

    update = add

    def _add_products(self, rows):
        products_finite = torch.ones((), dtype=torch.bool, device=self.device)
        for start in range(0, len(rows), self.max_rows):
            value = rows[start:start+self.max_rows].to(device=self.device, dtype=torch.float32)
            product = torch.mm(value.T, value)
            products_finite.logical_and_(torch.isfinite(product).all())
            self._sum.add_(product)
        # Read a single scalar per activation chunk, regardless of its
        # number of products. Give FP32 overflow precedence in diagnostics.
        status = (products_finite.to(torch.uint8) +
                  2 * torch.isfinite(self._sum).all().to(torch.uint8)).item()
        if not status & 1:
            raise ValueError("nonfinite FP32 covariance product")
        if not status & 2:
            raise ValueError("nonfinite FP64 covariance sum")

    def _add_fused(self, rows):
        if rows.device != self.device:
            rows = rows.to(self.device)
        if self._status is None:
            self._status = torch.zeros((), dtype=torch.int32, device=self.device)
        else:
            self._status.zero_()
        _launch_fused(rows, self._sum, self._status, self.max_rows)
        # The single scalar read per activation chunk.
        if self._status.item():
            raise ValueError("nonfinite FP32 covariance product")

    @torch.inference_mode()
    def snapshot(self) -> torch.Tensor:
        """Return owned FP32 storage without mutating the running sum."""
        if self._failed:
            raise RuntimeError("cannot export a Hessian after a failed partial update")
        result = self._sum.to(dtype=torch.float32)
        if self._fused:
            result = _mirror_upper(result)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("covariance cannot be represented as finite FP32 storage")
        return result
