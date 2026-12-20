# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
#
# Clean-room EXL3 torch reference kernel derived from the public EXL3 tensor
# format and documented runtime layout.

from __future__ import annotations

import math
import struct
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ..models._const import DEVICE
from ..utils.cpu_features import has_avx512_bf16
from ..utils.env import env_flag
from ..utils.logger import setup_logger
from ..utils.torch import TORCH_HAS_COMPILE, torch_compile
from ..exllamav3.modules.quant.exl3_lib.codebooks import get_codebook
from .exllamav3 import _torch_dtype, apply_keeping_row_scales, exl3_buffer_names, stored_codebook


log = setup_logger()

_EXL3_3INST_MULT = 89226354
_EXL3_3INST_ADD = 64248484
_EXL3_MCG_MULT = 0xCBAC1FED
_EXL3_MUL1_MULT = 0x83DCD12D
_EXL3_MUL1_ACC = 0x6400
_EXL3_LOP3_MASK = 0x8FFF8FFF
_EXL3_LOP3_BIAS = 0x3B603B60
_CPU_BF16X3_ENV = "GPTQMODEL_EXL3_CPU_BF16X3"
_CPU_BF16X3_MIN_WEIGHT_ELEMENTS = 1 << 19
_CPU_BF16X3_MIN_MACS = 1 << 23
# Bound each transient decode to 512 output columns without serializing many small GEMMs.
_EXL3_OUTPUT_TILES_PER_CHUNK = 32


@lru_cache(maxsize=1)
def _cpu_bf16x3_support() -> bool:
    """Return whether oneDNN BF16x3 FP32 matmul is usable on this host."""

    if not env_flag(_CPU_BF16X3_ENV, default=True):
        return False
    if not has_avx512_bf16() or not torch.backends.mkldnn.is_available():
        return False

    try:
        previous = torch.backends.mkldnn.matmul.fp32_precision
        torch.backends.mkldnn.matmul.fp32_precision = "bf16"
        torch.backends.mkldnn.matmul.fp32_precision = previous
    except (AttributeError, RuntimeError, ValueError):
        return False
    return True


def _cpu_bf16x3_should_use(rows: int, in_features: int, out_features: int) -> bool:
    """Return whether the BF16x3 GEMM is large enough to amortize dispatch."""

    if rows <= 0 or in_features <= 0 or out_features <= 0:
        return False
    weight_elements = in_features * out_features
    return (
        weight_elements >= _CPU_BF16X3_MIN_WEIGHT_ELEMENTS
        or rows * weight_elements >= _CPU_BF16X3_MIN_MACS
    )


@contextmanager
def _cpu_bf16x3_matmul():
    """Use oneDNN's BF16x3 FP32 matmul while preserving caller precision."""

    if not _cpu_bf16x3_support():
        yield
        return

    previous = torch.backends.mkldnn.matmul.fp32_precision
    if previous == "bf16":
        yield
        return

    torch.backends.mkldnn.matmul.fp32_precision = "bf16"
    try:
        yield
    finally:
        torch.backends.mkldnn.matmul.fp32_precision = previous


def _tensor_core_perm_values() -> list[int]:
    perm = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2
        r1 = r0 + 1
        r2 = r0 + 8
        r3 = r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        perm[t * 8 + 0] = r0 * 16 + c0
        perm[t * 8 + 1] = r1 * 16 + c0
        perm[t * 8 + 2] = r2 * 16 + c0
        perm[t * 8 + 3] = r3 * 16 + c0
        perm[t * 8 + 4] = r0 * 16 + c1
        perm[t * 8 + 5] = r1 * 16 + c1
        perm[t * 8 + 6] = r2 * 16 + c1
        perm[t * 8 + 7] = r3 * 16 + c1
    return perm


def _inverse_perm_values(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for index, value in enumerate(perm):
        inv[value] = index
    return inv


def _half_scalar_from_bits(bits: int) -> float:
    # Convert a uint16 bit pattern to its IEEE-754 binary16 (float16) value
    # without allocating a torch tensor. The previous implementation used
    # ``torch.tensor([bits], dtype=torch.uint16).view(torch.float16).item()``
    # at module import, which fails under a meta-device preload context with
    # ``RuntimeError: Tensor.item() cannot be called on meta tensors``. The
    # transformers AWQ pathway (``replace_with_awq_linear``) imports
    # ``gptqmodel.quantization`` inside ``with torch.device('meta'):``, which
    # triggered the failure for any GPTQ load on transformers >= 5.6.
    #
    # ``struct`` format ``<e`` is IEEE-754 binary16 little-endian and matches
    # ``torch.float16``'s byte layout on all supported platforms (x86_64 /
    # aarch64). The conversion is bit-equivalent to the tensor-based path.
    packed = struct.pack("<H", int(bits) & 0xFFFF)
    return float(struct.unpack("<e", packed)[0])


# ExLlamaV3's torch fallback decodes packed codebook values with shift
# operations. Keep those shifts behind helpers so Ascend 910B/CANN 9.1 beta can
# use arithmetic equivalents for operators that torch-npu does not expose as
# native device kernels, while CPU/CUDA/XPU keep the standard bitwise ops.
def _torch_shift_factor(shifts: int | torch.Tensor, device: torch.device) -> int | torch.Tensor:
    if torch.is_tensor(shifts):
        # Tensor shifts must be materialized on the target device; otherwise the
        # NPU arithmetic fallback would introduce cross-device operands.
        shifts_i64 = shifts.to(device=device, dtype=torch.int64)
        return torch.pow(torch.full_like(shifts_i64, 2), shifts_i64)
    return 1 << int(shifts)


def _torch_right_shift(values: torch.Tensor, shifts: int | torch.Tensor) -> torch.Tensor:
    if values.device.type != "npu":
        return torch.bitwise_right_shift(values, shifts)

    # CANN 9.1 beta on Ascend 910B may not provide bitwise_right_shift kernels
    # for these tensor paths. floor_divide by powers of two preserves arithmetic
    # right-shift behavior for signed packed int tensors and stays on-device.
    shifted = torch.floor_divide(values.to(torch.int64), _torch_shift_factor(shifts, values.device))
    return shifted.to(values.dtype)


def _torch_left_shift(values: torch.Tensor, shifts: int | torch.Tensor) -> torch.Tensor:
    if values.device.type != "npu":
        return torch.bitwise_left_shift(values, shifts)

    # Mirror left shift as multiplication by powers of two on NPU to avoid
    # missing-kernel or CPU-fallback paths in torch-npu.
    shifted = values.to(torch.int64) * _torch_shift_factor(shifts, values.device)
    return shifted.to(values.dtype)


_EXL3_MUL1_INV = _half_scalar_from_bits(0x1EEE)
_EXL3_MUL1_BIAS = _half_scalar_from_bits(0xC931)


@lru_cache(maxsize=None)
def _tensor_core_perm(device_type: str, device_index: int | None) -> torch.Tensor:
    device = torch.device(device_type, device_index)
    return torch.tensor(_tensor_core_perm_values(), dtype=torch.long, device=device)


@lru_cache(maxsize=None)
def _tensor_core_perm_i(device_type: str, device_index: int | None) -> torch.Tensor:
    device = torch.device(device_type, device_index)
    return torch.tensor(_inverse_perm_values(_tensor_core_perm_values()), dtype=torch.long, device=device)


@lru_cache(maxsize=None)
def _hadamard_128(device_type: str, device_index: int | None) -> torch.Tensor:
    device = torch.device(device_type, device_index)
    had = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while had.shape[0] < 128:
        had = torch.cat(
            (
                torch.cat((had, had), dim=1),
                torch.cat((had, -had), dim=1),
            ),
            dim=0,
        )
    had *= 1.0 / math.sqrt(128.0)
    return had.contiguous()


@lru_cache(maxsize=None)
def _codebook_lut(
    codebook: str,
    device_type: str,
    device_index: int | None,
) -> torch.Tensor:
    device = torch.device(device_type, device_index)
    values = torch.arange(1 << 16, dtype=torch.int64, device=device)

    if codebook == "3inst":
        raw = (values * _EXL3_3INST_MULT + _EXL3_3INST_ADD) & 0xFFFFFFFF
        raw = _EXL3_LOP3_BIAS ^ (raw & _EXL3_LOP3_MASK)
        halves = torch.stack(
            (
                (raw & 0xFFFF).to(torch.uint16),
                (_torch_right_shift(raw, 16) & 0xFFFF).to(torch.uint16),
            ),
            dim=-1,
        ).contiguous()
        floats = halves.view(torch.float16).to(torch.float32)
        # Native __hadd rounds to half before widening the decoded value.
        return (floats[..., 0] + floats[..., 1]).half().float().contiguous()

    if codebook == "mcg":
        raw = (values * _EXL3_MCG_MULT) & 0xFFFFFFFF
        raw = _EXL3_LOP3_BIAS ^ (raw & _EXL3_LOP3_MASK)
        halves = torch.stack(
            (
                (raw & 0xFFFF).to(torch.uint16),
                (_torch_right_shift(raw, 16) & 0xFFFF).to(torch.uint16),
            ),
            dim=-1,
        ).contiguous()
        floats = halves.view(torch.float16).to(torch.float32)
        # Native __hadd rounds to half before widening the decoded value.
        return (floats[..., 0] + floats[..., 1]).half().float().contiguous()

    if codebook == "mul1":
        raw = (values * _EXL3_MUL1_MULT) & 0xFFFFFFFF
        byte_sum = (
            (raw & 0xFF)
            + (_torch_right_shift(raw, 8) & 0xFF)
            + (_torch_right_shift(raw, 16) & 0xFF)
            + (_torch_right_shift(raw, 24) & 0xFF)
        )
        accum = (byte_sum + _EXL3_MUL1_ACC).to(torch.uint16).contiguous()
        floats = accum.view(torch.float16).to(torch.float32)
        # These half operands are exact in FP32; native __hfma rounds once,
        # after the add, not between the multiply and add.
        return (floats * _EXL3_MUL1_INV + _EXL3_MUL1_BIAS).half().float().contiguous()

    raise ValueError(f"Unsupported EXL3 codebook: {codebook}")


def _hadamard_for(x: torch.Tensor) -> torch.Tensor:
    """Return the cached 128x128 Hadamard matrix in ``x``'s device and dtype.

    ``_hadamard_128`` is cached in FP32, but ``x`` is FP16/BF16 on an
    accelerator (``_forward_eager`` casts to FP16 off CPU). ``torch.matmul``
    requires matching dtypes, so an FP32 matrix against FP16 activations raised
    on ROCm. Cast to the activation dtype (cached per dtype) so the fused
    EQUALITY backend executes instead of failing at the first forward.
    """
    had = _hadamard_128(x.device.type, x.device.index)
    if had.dtype != x.dtype:
        had = _hadamard_128_as(x.device.type, x.device.index, x.dtype)
    return had


@lru_cache(maxsize=None)
def _hadamard_128_as(device_type: str, device_index: int | None, dtype: torch.dtype) -> torch.Tensor:
    return _hadamard_128(device_type, device_index).to(dtype=dtype)


@lru_cache(maxsize=None)
def _slice_mix(m: int, device_type: str, device_index: int | None, dtype: torch.dtype) -> torch.Tensor:
    """Sylvester H_m / sqrt(m): the cross-slice stage of an (m * 128)-wide rotation (H_R = H_m kron H_128)."""
    had = torch.ones((1, 1), dtype=torch.float32, device=torch.device(device_type, device_index))
    while had.shape[0] < m:
        had = torch.cat((torch.cat((had, had), dim=1), torch.cat((had, -had), dim=1)), dim=0)
    return (had / math.sqrt(m)).to(dtype=dtype).contiguous()


def _rotation_slices(width: int, rotation: int, what: str) -> int:
    if rotation < 128 or rotation & (rotation - 1) or width % rotation:
        raise ValueError(f"EXL3 {what} rotation block {rotation} must be a power of two >= 128 dividing {width}.")
    return rotation // 128


def _apply_hadamard_left(x: torch.Tensor, rotation: int = 128) -> torch.Tensor:
    if x.shape[0] % 128 != 0:
        raise ValueError(f"EXL3 expects in_features to be divisible by 128, got {x.shape[0]}.")
    m = _rotation_slices(x.shape[0], rotation, "input")
    had = _hadamard_for(x)
    y = (had @ x.view(-1, 128, x.shape[1])).view_as(x)
    if m == 1:
        return y
    mix = _slice_mix(m, x.device.type, x.device.index, x.dtype)
    return (mix @ y.view(-1, m, 128 * x.shape[1])).view_as(x)


def _apply_hadamard_right(x: torch.Tensor, rotation: int = 128) -> torch.Tensor:
    if x.shape[1] % 128 != 0:
        raise ValueError(f"EXL3 expects out_features to be divisible by 128, got {x.shape[1]}.")
    m = _rotation_slices(x.shape[1], rotation, "output")
    had = _hadamard_for(x)
    y = (x.view(x.shape[0], -1, 128) @ had).view_as(x)
    if m == 1:
        return y
    mix = _slice_mix(m, x.device.type, x.device.index, x.dtype)
    return (mix @ y.reshape(-1, m, 128)).view_as(x)


class ExllamaV3TorchLinear(nn.Module):
    QUANT_TYPE = "exl3"
    SUPPORTS_SHARDS = True
    SUPPORTS_DEVICES = [DEVICE.ALL]

    def __init__(
        self,
        *,
        in_features: int,
        out_features: int,
        name: str,
        tensor_storage: Optional[Dict[str, Any]] = None,
        tensors: Optional[Dict[str, torch.Tensor]] = None,
        out_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.name = name
        self.out_dtype = out_dtype
        self.tensor_storage = tensor_storage or {}
        self.optimized = False
        self._compiled_forward = None

        self.weight = torch.zeros((1,), dtype=torch.float16, device="meta")

        self._exl3_buffer_names = exl3_buffer_names()
        if tensors is not None:
            for buffer_name in self._exl3_buffer_names:
                tensor = tensors.get(buffer_name)
                if tensor is None:
                    setattr(self, buffer_name, None)
                else:
                    self.register_buffer(buffer_name, tensor)
            return

        stored_tensors = (self.tensor_storage or {}).get("stored_tensors", {})
        for buffer_name in self._exl3_buffer_names:
            metadata = stored_tensors.get(f"{name}.{buffer_name}")
            if metadata is None:
                setattr(self, buffer_name, None)
                continue

            shape = tuple(metadata["shape"])
            dtype = _torch_dtype(metadata["torch_dtype"])
            self.register_buffer(buffer_name, torch.empty(shape, dtype=dtype, device="meta"))

    @classmethod
    def from_tensors(
        cls,
        *,
        in_features: int,
        out_features: int,
        name: str,
        tensors: Dict[str, torch.Tensor],
    ) -> "ExllamaV3TorchLinear":
        return cls(
            in_features=in_features,
            out_features=out_features,
            name=name,
            tensors=tensors,
        )

    def post_init(self) -> None:
        """EXL3 has no runtime cache to initialize."""

    def _codebook_name(self) -> str:
        """The stored codebook; buffers of two codebooks, or a FITQ set that fails its validator, are refused."""
        codebook = stored_codebook(self)
        if codebook.marker_suffix == "fitq":
            self._validate_fitq()
        return codebook.name

    def _validate_fitq(self, *, allow_meta: bool = False):
        """Return the stored code after validating the current buffers; cache only complete value checks."""
        from ..exllamav3.modules.quant.exl3_lib.fitq import storage_rotation, validate_fitq_tensors

        tensors = {key: getattr(self, key, None) for key in self._exl3_buffer_names}
        declared = self.tensor_storage.get("codebook")
        rotation = storage_rotation(self.tensor_storage)
        # Metadata-only validation is intentionally uncached: materialization
        # must run the full check, not reuse a successful shape check.
        if allow_meta and any(value is not None and value.device.type == "meta"
                              for value in tensors.values()):
            return validate_fitq_tensors(tensors, name=self.name, allow_meta=True, declared=declared,
                                         rotation=rotation)
        signature = (declared, rotation, *(
            (id(value), None if value is None or value.is_inference() else value._version)
            for value in tensors.values()
        ))
        cached = getattr(self, "_fitq_validated", None)
        if cached is None or cached[0] != signature:
            cached = (signature, validate_fitq_tensors(tensors, name=self.name, declared=declared,
                                                       rotation=rotation))
            self._fitq_validated = cached
        return cached[1]

    def _bits_per_weight(self) -> int | float:
        trellis = getattr(self, "trellis", None)
        if trellis is None:
            raise RuntimeError(f"EXL3 module `{self.name}` is missing `trellis`.")
        codebook = stored_codebook(self)
        codebook_name = codebook.name
        if codebook.marker_suffix == "fitq":
            return self._validate_fitq(allow_meta=True).rate  # FITQ q3k2p5: 2.5 (40 int16 per tile)
        width = int(trellis.shape[-1])
        if codebook_name == "mul1" and width in (24, 40, 56):
            return width / 16.0
        return int(width // 16)

    def _runtime_weight_dtype(self) -> torch.dtype:
        trellis = getattr(self, "trellis", None)
        if trellis is None or trellis.device.type == "cpu":
            return torch.float32
        return torch.float16

    def _stored_features(self) -> tuple[int, int]:
        """Validate full Hadamard storage against the logical linear shape."""
        trellis = getattr(self, "trellis", None)
        # Packing width is `bits` 16-bit words, so it is always a multiple of 16.
        # The upper bound follows from the bit width, not a fixed 128: EXL3
        # supports 2..16 bits (16 bits -> 256 words), and capping at 128/8 bits
        # rejected every valid 10/12/16-bit checkpoint. ``_bits_per_weight()``
        # derives the same value from this dimension.
        # FITQ tiles are 16 * rate int16, which for q3k2p5 (2.5 bits) is 40: not a multiple of 16. The FITQ
        # validator (`_validate_fitq`) owns that width check.
        codebook = stored_codebook(self) if trellis is not None else None
        codebook_name = None if codebook is None else codebook.name
        fitq = codebook is not None and codebook.marker_suffix == "fitq"
        if fitq and trellis is not None and trellis.ndim == 2 and trellis.dtype == torch.uint8:
            outputs, inputs = int(trellis.shape[0]), int(trellis.shape[1])
        else:
            if fitq:
                from ..exllamav3.modules.quant.exl3_lib.fitq import TILE_WIDTHS
                width_ok = trellis is not None and int(trellis.shape[-1]) in TILE_WIDTHS
            elif codebook_name == "mul1":
                width = int(trellis.shape[-1])
                width_ok = (width % 16 == 0) or (width in (24, 40, 56))
            else:
                width_ok = trellis is not None and trellis.shape[-1] % 16 == 0
            if (trellis is None or trellis.ndim != 3 or trellis.dtype != torch.int16 or trellis.shape[-1] <= 0
                    or not width_ok):
                raise ValueError(f"EXL3 module `{self.name}` has invalid trellis geometry or dtype")
            inputs, outputs = int(trellis.shape[0]) * 16, int(trellis.shape[1]) * 16
        padded_outputs = ((self.out_features + 127) // 128) * 128
        if (self.in_features <= 0 or self.out_features <= 0
                or inputs != self.in_features or inputs % 128 != 0
                or outputs != padded_outputs):
            raise ValueError(f"EXL3 module `{self.name}` storage differs from logical dimensions or 128-channel padding")
        # FITQ sign records are [width / R, R] (they carry the rotation block width R); the classic ones are flat.
        for suffix, expected in (("suh", inputs), ("svh", outputs)):
            scale = getattr(self, suffix, None)
            if scale is None or scale.numel() != expected or scale.ndim != (2 if fitq else 1):
                raise ValueError(f"EXL3 module `{self.name}` has invalid {suffix} geometry")
        bias = getattr(self, "bias", None)
        if bias is not None and tuple(bias.shape) != (self.out_features,):
            raise ValueError(f"EXL3 module `{self.name}` has invalid logical bias geometry")
        return inputs, outputs

    def _rotation(self) -> tuple[int, int]:
        """(input, output) rotation block widths: a FITQ set's sign records carry them; the classic layout implies
        128 x 128."""
        if stored_codebook(self).marker_suffix == "fitq":
            from ..exllamav3.modules.quant.exl3_lib.fitq import fitq_rotation

            self._validate_fitq()
            return fitq_rotation({"suh": getattr(self, "suh"), "svh": getattr(self, "svh")})
        return 128, 128

    def _unpack_indices(
        self,
        tile_n_start: int = 0,
        tile_n_end: Optional[int] = None,
    ) -> torch.Tensor:
        trellis = getattr(self, "trellis", None)
        if trellis is None:
            raise RuntimeError(f"EXL3 module `{self.name}` is missing `trellis`.")
        if trellis.device.type == "meta":
            raise RuntimeError(f"EXL3 module `{self.name}` has not been materialized from checkpoint tensors yet.")

        self._stored_features()
        if tile_n_end is None:
            tile_n_end = int(trellis.shape[1])
        if not 0 <= tile_n_start < tile_n_end <= int(trellis.shape[1]):
            raise ValueError(
                f"Invalid EXL3 output tile range [{tile_n_start}, {tile_n_end}) "
                f"for {trellis.shape[1]} tiles."
            )

        bits = self._bits_per_weight()
        if not isinstance(bits, int) and not float(bits).is_integer():
            ka = int(bits)
            bpb = 16 * ka + 8
            nw = bpb // 2
            ring_bits = nw * 32
            pair_bits = 2 * ka + 1
            words16 = (trellis[:, tile_n_start:tile_n_end].to(torch.int64) & 0xFFFF).contiguous()
            pairs = words16.view(*words16.shape[:-1], nw, 2)
            u32 = _torch_left_shift(pairs[..., 1], 16) | pairs[..., 0]
            idx = torch.arange(256, device=u32.device, dtype=torch.int64)
            s_end = (idx >> 1) * pair_bits + torch.where((idx & 1) == 0, ka, pair_bits)
            starts = (s_end - 16) % ring_bits
            wi = starts // 32
            wn = (wi + 1) % nw
            o = starts % 32
            a = u32[..., wi]
            b = u32[..., wn]
            in_one = _torch_right_shift(a, (16 - o).clamp_min(0)) & 0xFFFF
            split_shift = (o - 16).clamp_min(0)
            hi_mask = _torch_left_shift(torch.ones_like(o), (32 - o).clamp(1, 31)) - 1
            hi_bits = _torch_left_shift(a & hi_mask, split_shift)
            lo_bits = _torch_right_shift(b, (48 - o).clamp_max(31))
            return torch.where(o <= 16, in_one, (hi_bits | lo_bits) & 0xFFFF)

        bits = int(bits)
        mask = (1 << bits) - 1
        words = (trellis[:, tile_n_start:tile_n_end].to(torch.int32) & 0xFFFF).contiguous()
        words = words.view(*words.shape[:-1], -1, 2).flip(-1).reshape(*words.shape)
        words = words.view(*words.shape[:-1], 16, bits)

        # Unpack all 16 positions in one pass. Each position selects one of the
        # `bits` words and, for widths that do not divide 16, may straddle two
        # words. The result is laid out tile-major so it is already the
        # [..., 256] symbol stream consumed by the state recurrence below.
        positions = torch.arange(16, device=words.device, dtype=torch.long)
        bit_offsets = positions * bits
        word_idx = bit_offsets // 16
        bit_in_word = bit_offsets % 16
        direct_shift = torch.where(
            bit_in_word + bits <= 16,
            16 - bit_in_word - bits,
            torch.zeros_like(bit_in_word),
        )
        value = (_torch_right_shift(words[..., word_idx], direct_shift) & mask).to(torch.long)
        if 16 % bits:
            bits_first = 16 - bit_in_word
            bits_second = (bits - bits_first).clamp_min(0)
            high = _torch_left_shift(
                words[..., word_idx] & ((1 << bits_first) - 1),
                bits_second,
            )
            low = _torch_right_shift(
                words[..., (word_idx + 1).clamp_max(bits - 1)],
                16 - bits_second,
            )
            value = torch.where(bit_in_word + bits > 16, (high | low) & mask, value)
        symbols = value.reshape(*words.shape[:-2], 256)

        warmup = (16 + bits - 1) // bits - 1
        if warmup == 0:
            return symbols & 0xFFFF

        # The EXL3 stream is tail-biting: encoded[i] is the low 16 bits of the
        # sliding window ending at i, with the previous `warmup` symbols taken
        # from the end of the 256-symbol block. Build all windows at once
        # instead of replaying the recurrence 256 times in Python.
        padded = torch.cat((symbols[..., -warmup:], symbols), dim=-1)
        windows = padded.unfold(-1, warmup + 1, 1)
        weights = torch.tensor(
            [1 << (bits * (warmup - index)) for index in range(warmup + 1)],
            dtype=torch.long,
            device=symbols.device,
        )
        return (windows * weights).sum(dim=-1) & 0xFFFF

    def _decode_inner_weight(
        self,
        tile_n_start: int = 0,
        tile_n_end: Optional[int] = None,
    ) -> torch.Tensor:
        trellis = getattr(self, "trellis", None)
        if trellis is None:
            raise RuntimeError(f"EXL3 module `{self.name}` is missing `trellis`.")
        if trellis.device.type == "meta":
            raise RuntimeError(f"EXL3 module `{self.name}` has not been materialized from checkpoint tensors yet.")

        codebook = self._codebook_name()
        if stored_codebook(self).marker_suffix == "fitq":
            # FITQ 2.0 tiles (and plain8 raw row-major u8 [N, K]) decode straight to the rotated weight.
            from ..exllamav3.modules.quant.exl3_lib.fitq import PLAIN8, reconstruct_rotated

            self._stored_features()
            code = self._validate_fitq()
            srow = getattr(self, "fitq_srow")
            if code is PLAIN8:
                end = int(trellis.shape[0]) // 16 if tile_n_end is None else tile_n_end
                return reconstruct_rotated(
                    trellis[tile_n_start * 16:end * 16, :], srow[tile_n_start * 16:end * 16], code
                ).contiguous()
            end = int(trellis.shape[1]) if tile_n_end is None else tile_n_end
            return reconstruct_rotated(
                trellis[:, tile_n_start:end], srow[tile_n_start * 16:end * 16], code
            ).contiguous()

        encoded = self._unpack_indices(tile_n_start, tile_n_end)
        lut = _codebook_lut(codebook, trellis.device.type, trellis.device.index)
        decoded = lut[encoded]

        perm_i = _tensor_core_perm_i(trellis.device.type, trellis.device.index)
        decoded = decoded[..., perm_i]
        tiles_k, tiles_n = decoded.shape[:2]
        inner = decoded.view(tiles_k, tiles_n, 16, 16).permute(0, 2, 1, 3).reshape(
            tiles_k * 16, tiles_n * 16
        )
        return inner.contiguous().to(torch.float32)

    def get_inner_weight_tensor(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        inner = self._decode_inner_weight()
        target_dtype = dtype or self._runtime_weight_dtype()
        if inner.dtype == target_dtype:
            return inner
        return inner.to(dtype=target_dtype)

    def _materialize_weight_fp32(self) -> torch.Tensor:
        inner = self._decode_inner_weight()
        rotation_in, rotation_out = self._rotation()
        inner = _apply_hadamard_left(inner, rotation_in)
        inner *= getattr(self, "suh").to(dtype=torch.float32).reshape(-1, 1)
        inner = _apply_hadamard_right(inner, rotation_out)
        inner *= getattr(self, "svh").to(dtype=torch.float32).reshape(1, -1)
        return inner[:, :self.out_features].contiguous()

    def get_weight_tensor(self, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        weight = self._materialize_weight_fp32()
        target_dtype = dtype or self._runtime_weight_dtype()
        if weight.dtype == target_dtype:
            return weight
        return weight.to(dtype=target_dtype)

    def get_bias_tensor(self) -> torch.Tensor | None:
        return getattr(self, "bias", None)

    def _forward_chunked(self, x_2d: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
        _, stored_outputs = self._stored_features()
        if x_2d.shape[0] == 0:
            return x_2d.new_empty((0, self.out_features))

        rotation_in, rotation_out = self._rotation()
        suh = getattr(self, "suh").to(dtype=compute_dtype).flatten()
        svh = getattr(self, "svh").to(dtype=compute_dtype).flatten()
        x_work = _apply_hadamard_right(x_2d * suh, rotation_in)
        y = torch.empty(
            (x_2d.shape[0], self.out_features),
            dtype=compute_dtype,
            device=x_2d.device,
        )

        tiles_n = stored_outputs // 16
        # Whole output rotation blocks per chunk: both are powers of two, so the larger is a multiple of the other.
        step = max(_EXL3_OUTPUT_TILES_PER_CHUNK, rotation_out // 16)
        for tile_n_start in range(0, tiles_n, step):
            tile_n_end = min(tile_n_start + step, tiles_n)
            out_start = tile_n_start * 16
            out_end = tile_n_end * 16
            chunk = self._decode_inner_weight(tile_n_start, tile_n_end).to(dtype=compute_dtype)
            y_chunk = _apply_hadamard_right(x_work @ chunk, rotation_out)
            y_chunk *= svh[out_start:out_end]
            logical_end = min(out_end, self.out_features)
            y[:, out_start:logical_end] = y_chunk[:, :logical_end - out_start]
        return y

    def _forward_eager(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        compute_dtype = torch.float32
        x_2d = x.reshape(-1, self.in_features).to(compute_dtype)
        if x.device.type == "cpu" and _cpu_bf16x3_should_use(
            x_2d.shape[0],
            self.in_features,
            self.out_features,
        ):
            with _cpu_bf16x3_matmul():
                y = self._forward_chunked(x_2d, compute_dtype)
        else:
            y = self._forward_chunked(x_2d, compute_dtype)
        bias = getattr(self, "bias", None)
        if bias is not None:
            y = y + bias.to(dtype=compute_dtype)
        y = y.view(*x.shape[:-1], self.out_features)
        return y.to(input_dtype)

    def optimize(
        self,
        backend: str = "inductor",
        mode: Optional[str] = None,
        fullgraph: bool = False,
    ) -> "ExllamaV3TorchLinear":
        """Compile the CPU decode path after the caller explicitly opts in."""

        if self.optimized:
            return self
        if not TORCH_HAS_COMPILE:
            return self

        trellis = getattr(self, "trellis", None)
        if trellis is None or trellis.device.type != "cpu":
            return self

        compiled = torch_compile(
            self._forward_eager,
            backend=backend,
            mode=mode,
            fullgraph=fullgraph,
        )
        if compiled is self._forward_eager:
            return self

        self._compiled_forward = compiled
        self.optimized = True
        log.info.once("Optimize: `ExllamaV3TorchLinear` CPU compilation triggered.")
        return self

    def _invalidate_compiled(self) -> None:
        self._compiled_forward = None
        self.optimized = False

    def _apply(self, fn, recurse=True):
        result = apply_keeping_row_scales(self, super()._apply, fn, recurse)
        self._invalidate_compiled()
        return result

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self._invalidate_compiled()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        compiled = self._compiled_forward
        if compiled is None:
            return self._forward_eager(x)

        try:
            return compiled(x)
        except Exception as exc:
            log.warn.once(
                f"EXL3 compiled CPU forward failed; falling back to eager: {exc}"
            )
            self._invalidate_compiled()
            return self._forward_eager(x)

    def _multiplier_value(self, name: str) -> Optional[int]:
        tensor = getattr(self, name, None)
        if tensor is None:
            return None
        if tensor.device.type == "meta":
            stored = self.tensor_storage.get(f"{name}_multiplier")
            return int(stored) if stored is not None else None
        return int(tensor.view(torch.uint32).item())

    def tensor_storage_entry(self) -> Dict[str, Any]:
        stored_tensors: Dict[str, Dict[str, Any]] = {}
        for buffer_name in self._exl3_buffer_names:
            tensor = getattr(self, buffer_name, None)
            if tensor is None:
                continue
            stored_tensors[f"{self.name}.{buffer_name}"] = {
                "shape": list(tensor.shape),
                "torch_dtype": str(tensor.dtype).split(".")[-1],
            }

        entry: Dict[str, Any] = {
            "stored_tensors": stored_tensors,
            "quant_format": "exl3",
            "bits_per_weight": self._bits_per_weight(),
        }

        mcg_multiplier = self._multiplier_value("mcg")
        if mcg_multiplier is not None:
            entry["mcg_multiplier"] = mcg_multiplier

        mul1_multiplier = self._multiplier_value("mul1")
        if mul1_multiplier is not None:
            entry["mul1_multiplier"] = mul1_multiplier

        if stored_codebook(self).marker_suffix == "fitq":
            from ..exllamav3.modules.quant.exl3_lib.fitq import fitq_rotation, rotation_record

            entry["codebook"] = self._validate_fitq(allow_meta=True).name
            entry["rotation"] = rotation_record(fitq_rotation({"suh": self.suh, "svh": self.svh}))

        return entry


__all__ = ["ExllamaV3TorchLinear"]
