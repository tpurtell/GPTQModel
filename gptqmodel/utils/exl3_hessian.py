# SPDX-License-Identifier: Apache-2.0
"""Accurate bounded FP32 XTX products with an FP64 running sum.

The quantizer still receives ordinary FP32 raw covariance. Native activations,
row order, sample counts, damping, Hadamard transforms and factorization are
unchanged. Keeping the outer sum in FP64 avoids losing small contributions
when a full calibration stream contains thousands of bounded products.

Contract, per ``add`` call: its rows split into consecutive products of at
most ``max_rows`` rows, counted from the first row of that call. Each product
is the FP32 ``X_b^T X_b`` that cuBLAS SGEMM returns (TF32 off). The FP64 sum
adds the products one at a time, in order, as exact FP32 to FP64 conversions.
Snapshots round the FP64 sum to FP32.

On CUDA a fused kernel produces the same bits faster. Each product element is
a sequential FP32 FMA chain over the product's rows from zero, which is what
cuBLAS's SIMT SGEMM computes for full products and most partial ones. Each
64x64 output tile keeps its FP64 total in registers across all products of one
call, so the FP64 sum is read and written once per call instead of once per
product, and the FP32 products are never stored. Products are symmetric, so
only the upper triangle is computed and snapshots mirror it. Before first use
on a device and width, every row count 1..max_rows is compared bit for bit
with cuBLAS; products with a row count that differs come from cuBLAS, and the
whole accumulator uses cuBLAS when full products differ, any cuBLAS product is
asymmetric, or the check itself fails. Rows in a layout the check does not
cover switch the accumulator to cuBLAS for good, after mirroring its sum.
"""
from __future__ import annotations

import os
import threading
import warnings

import torch

from .tf32 import TF32_OFF, cuda_matmul_uses_tf32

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
_SELF_CHECK_LOCK = threading.Lock()
# Host rows reach the device in product-aligned pieces of at most this size.
_STAGE_BYTES = 256 << 20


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
                  *, block: int | None = None, block_k: int = 32, num_warps: int = 4,
                  num_stages: int = 3):
    width = total.shape[0]
    block = block or _fused_block(width, total.device)
    tiles = _tiles(width, block, total.device)
    padded = -(-max_rows // block_k) * block_k
    # Triton launches on the current device's current stream.
    with torch.cuda.device(total.device):
        _fused_upper_kernel[(len(tiles) // 2,)](
            rows, rows.stride(0), rows.stride(1), total, status, tiles, width, len(rows),
            PRODUCT_ROWS=max_rows, PADDED_ROWS=padded, BLOCK=block, BLOCK_K=block_k,
            num_warps=num_warps, num_stages=num_stages)


def _mirror_upper(matrix: torch.Tensor) -> torch.Tensor:
    upper = torch.ones(matrix.shape, dtype=torch.bool, device=matrix.device).triu_()
    return torch.where(upper, matrix, matrix.T)


def _mirror_upper_in_place(matrix: torch.Tensor, block: int = 1024):
    """Copy the upper triangle onto the lower one with bounded temporaries."""
    width = matrix.shape[0]
    mask = torch.ones((block, block), dtype=torch.bool, device=matrix.device).triu_()
    for start in range(0, width, block):
        end = min(start + block, width)
        matrix[start:end, :start].copy_(matrix[:start, start:end].T)
        diagonal = matrix[start:end, start:end]
        size = end - start
        diagonal.copy_(torch.where(mask[:size, :size], diagonal, diagonal.T))


def _cublas_product(rows: torch.Tensor, device) -> torch.Tensor:
    value = rows.to(device=device, dtype=torch.float32)
    return torch.mm(value.T, value)


def _trusted_rows(width: int, device: torch.device, max_rows: int) -> frozenset:
    """Product row counts whose fused products equal cuBLAS products bit for bit.

    cuBLAS picks its kernel from the GEMM shape, so each row count 1..max_rows
    is checked once per device and width, on a fresh aligned FP32 buffer like
    the ones the cuBLAS path multiplies.
    """
    key = (device, width, max_rows)
    with _SELF_CHECK_LOCK:
        if key not in _SELF_CHECK:
            try:
                _SELF_CHECK[key] = _check_rows(width, device, max_rows)
            except Exception as error:  # compile or resource failure: keep the exact path
                warnings.warn(f"fused k128 Hessian kernel unavailable at width {width} on {device} "
                              f"({type(error).__name__}: {error}); using cuBLAS products",
                              RuntimeWarning, stacklevel=3)
                _SELF_CHECK[key] = frozenset()
            if max_rows not in _SELF_CHECK[key]:
                warnings.warn(f"fused k128 Hessian kernel differs from cuBLAS at width {width} on {device}; "
                              "using cuBLAS products", RuntimeWarning, stacklevel=3)
        return _SELF_CHECK[key]


def _check_rows(width, device, max_rows):
    generator = torch.Generator(device="cpu").manual_seed(width * 131 + max_rows)
    shape = (max_rows, width)
    rows = (torch.randn(shape, generator=generator) * torch.exp2(
        torch.randint(-6, 7, shape, generator=generator).float())).to(device)
    total = torch.empty((width, width), dtype=torch.float64, device=device)
    status = torch.zeros((), dtype=torch.int32, device=device)
    trusted = []
    for count in range(1, max_rows + 1):
        product = _cublas_product(rows[:count], device)
        # Snapshots mirror the upper triangle, which is exact only if every
        # product that reaches the sum is symmetric, cuBLAS tails included.
        if not torch.equal(product.view(torch.int32), product.T.contiguous().view(torch.int32)):
            return frozenset()
        _launch_fused(rows[:count], total.zero_(), status, max_rows)
        if torch.equal(total.float().triu_().view(torch.int32), product.triu().view(torch.int32)):
            trusted.append(count)
        del product
    return frozenset(trusted) if not status.item() else frozenset()


class BoundedHessianAccumulator:
    def __init__(self, width: int, *, device="cuda:0", max_rows: int = 128,
                 fail_stop: bool = False, kernel: str = "auto", defer_status: bool = False):
        """``defer_status``: for chunks that the fused kernel takes whole, its status is read once, in ``snapshot``, and
        not after every ``add``, so such a chunk does not wait for the device. A chunk with a tail of an unchecked row
        count takes that tail from cuBLAS, and ``add`` still reads the status for it. A nonfinite product never leaves
        as a Hessian. Needs ``fail_stop``."""
        if type(width) is not int or width <= 0:
            raise ValueError("Hessian width must be a positive integer")
        if type(max_rows) is not int or not 1 <= max_rows <= 128:
            raise ValueError("Hessian products require 1..128 actual rows")
        if kernel not in KERNELS:
            raise ValueError(f"Hessian kernel must be one of {KERNELS}")
        self.width, self.max_rows = width, max_rows
        if defer_status and not fail_stop:
            raise ValueError("a deferred status cannot leave a bad observation to its caller")
        self.fail_stop, self.defer_status = fail_stop, defer_status
        self._sum = torch.zeros((width, width), device=device, dtype=torch.float64)
        self.count = 0
        self._failed = False
        if kernel == "fused" and (self.device.type != "cuda" or triton is None):
            raise ValueError("the fused Hessian kernel requires CUDA and Triton")
        if kernel == "auto" and os.environ.get("GPTQMODEL_EXL3_HESSIAN_KERNEL") in KERNELS:
            kernel = os.environ["GPTQMODEL_EXL3_HESSIAN_KERNEL"]
        if self.device.type != "cuda" or triton is None:
            kernel = "torch"
        self._requested = kernel
        # Product row counts the fused kernel may take: decided at the first add.
        self._trusted = frozenset() if kernel == "torch" else None
        self._status = None

    @property
    def device(self):
        return self._sum.device

    @property
    def kernel(self) -> str:
        return "fused" if self._trusted else "torch"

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
        if self.device.type == "cuda":
            if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
                raise ValueError("Hessian products require IEEE FP32 matmul and are refused while "
                                 "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 is set, whatever the PyTorch setting: start the "
                                 "process without it")
            if cuda_matmul_uses_tf32():
                raise ValueError(f"Hessian products require IEEE FP32 matmul: {TF32_OFF}")
        if self._trusted is None and not self._fusable(rows):
            # The sum is still zero: take the exact path from the start.
            self._trusted = frozenset()
        if self._trusted is None:
            trusted = _trusted_rows(self.width, self.device, self.max_rows)
            if self.max_rows not in trusted:
                if self._requested == "fused":
                    raise ValueError("the fused Hessian kernel differs from cuBLAS products here")
                trusted = frozenset()
            self._trusted = trusted
        try:
            if self._trusted and not self._fusable(rows):
                self._leave_fused()
            if self._trusted:
                self._add_fused(rows)
            else:
                self._add_products(rows)
        except BaseException:
            self._failed = True
            raise
        self.count += len(rows)
        return len(rows)

    update = add

    def _fusable(self, rows) -> bool:
        # The self check qualifies cuBLAS on row-major, 256-byte aligned FP32
        # operands. Slices of contiguous rows convert to fresh row-major
        # buffers (other dtypes, host rows) or are aligned row-major views
        # (device FP32 at widths that are multiples of 64). Any other layout
        # reaches cuBLAS as-is and keeps the exact path.
        if not rows.is_contiguous():
            return False
        return (rows.device != self.device or rows.dtype != torch.float32
                or (self.width % 64 == 0 and rows.data_ptr() % 256 == 0))

    def _leave_fused(self):
        # Every product so far was symmetric, so the mirrored upper triangle
        # is the full sum the cuBLAS path would hold.
        _mirror_upper_in_place(self._sum)
        self._trusted = frozenset()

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
        if self._status is None:
            self._status = torch.zeros((), dtype=torch.int32, device=self.device)
        elif not self.defer_status:
            self._status.zero_()
        tail = len(rows) % self.max_rows
        # A tail product with an unchecked row count is the last product of
        # this call: take it from cuBLAS after the fused products.
        fused = len(rows) if not tail or tail in self._trusted else len(rows) - tail
        if rows.device == self.device:
            step = max(fused, 1)
        else:
            step = max(1, _STAGE_BYTES // (self.max_rows * self.width * rows.element_size())) * self.max_rows
        for start in range(0, fused, step):
            piece = rows[start:min(start + step, fused)].to(self.device)
            _launch_fused(piece, self._sum, self._status, self.max_rows)
        product = None
        if fused < len(rows):
            product = _cublas_product(rows[fused:], self.device)
            self._status.bitwise_or_(torch.isfinite(product).all().logical_not())
            self._status.bitwise_or_(2 * (product != product.T).any())
        elif self.defer_status:
            return                        # the fused kernel only sets the status; ``snapshot`` reads it
        # The single scalar read per activation chunk.
        status = self._status.item()
        if status & 1:
            raise ValueError("nonfinite FP32 covariance product")
        if product is not None:
            if status & 2:
                # Self-checked tails are symmetric; keep exactness if not.
                self._leave_fused()
            self._sum.add_(product)

    @torch.inference_mode()
    def snapshot(self) -> torch.Tensor:
        """Return owned FP32 storage without mutating the running sum."""
        if self._failed:
            raise RuntimeError("cannot export a Hessian after a failed partial update")
        if self.defer_status and self._status is not None and self._status.item() & 1:
            self._failed = True
            raise ValueError("nonfinite FP32 covariance product")
        result = self._sum.to(dtype=torch.float32)
        if self._trusted:
            # Fused products update only the upper triangle.
            _mirror_upper_in_place(result)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("covariance cannot be represented as finite FP32 storage")
        return result
