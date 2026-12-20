# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# Portions of this file are adapted from turboderp-org/exllamav3.
# Credits: TurboDerp / ExLlamaV3 contributors.

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

import torch
import torch.nn as nn

from ..exllamav3.modules.quant.exl3_lib.codebooks import (
    Codebook,
    codebook_for_tensors,
    codebook_tensor_suffixes,
    get_codebook,
)
from ..models._const import DEVICE, normalize_device


if TYPE_CHECKING:
    from ..exllamav3.modules.quant.exl3 import LinearEXL3


def exl3_buffer_names() -> tuple[str, ...]:
    """Every tensor an EXL3 module may hold, for the codebooks registered now.

    A module resolves this once, when it is built, and uses that one set to
    load, export and rebuild its state.
    """
    return ("trellis", "suh", "svh", "su", "sv", "bias", *codebook_tensor_suffixes())


def apply_keeping_row_scales(module: nn.Module, apply, fn, recurse):
    """``nn.Module._apply`` that moves a FITQ ``fitq_srow`` but never changes its dtype: the row scales are FP32 in the
    format (FP16 in packages encoded before FITQ 2.0), and a model-wide ``.half()`` or ``.to(bfloat16)`` would round
    them to values no encoder wrote."""
    srow = module._buffers.get("fitq_srow")
    result = apply(fn, recurse=recurse)
    moved = module._buffers.get("fitq_srow")
    if srow is not None and moved is not None and moved.dtype != srow.dtype:
        module._buffers["fitq_srow"] = srow.to(device=moved.device)
    return result


def stored_codebook(module: nn.Module) -> Codebook:
    """The codebook of a module's stored buffers: the one whose marker or extra
    tensors it holds (3INST when it holds none). Buffers of two codebooks are
    refused with ``ValueError``."""
    return codebook_for_tensors({
        name: getattr(module, name) for name in module._exl3_buffer_names if getattr(module, name, None) is not None
    })


def _torch_dtype(value: Any) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    if isinstance(value, str):
        return getattr(torch, value)
    raise TypeError(f"Unsupported torch dtype value: {value!r}")


class ExllamaV3Linear(nn.Module):
    QUANT_TYPE = "exl3"
    SUPPORTS_SHARDS = True
    SUPPORTS_DEVICES = [DEVICE.CUDA]

    @classmethod
    def validate_device(cls, device) -> None:
        if normalize_device(device) not in cls.SUPPORTS_DEVICES:
            raise NotImplementedError(
                "EXL3_EXLLAMA_V3 inference requires NVIDIA CUDA; use EXL3_TORCH on ROCm or CPU."
            )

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

        self.weight = torch.zeros((1,), dtype=torch.float16, device="meta")
        self._inner: Optional["LinearEXL3"] = None
        self._inner_signature: Optional[tuple[Any, ...]] = None
        self._torch_inner = None
        self._torch_inner_signature: Optional[tuple[Any, ...]] = None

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
    ) -> "ExllamaV3Linear":
        return cls(
            in_features=in_features,
            out_features=out_features,
            name=name,
            tensors=tensors,
        )

    def _bias_version(self) -> Optional[int]:
        """Version counter of the logical bias owned by this module.

        ``_ensure_inner`` hands ``LinearEXL3`` a *widened copy* of ``bias`` when
        ``out_features`` is padded, so the kernel no longer aliases the live
        parameter. In-place writes (``bias.add_``, adapter merges, scale
        folding) would then be invisible. ``Tensor._version`` bumps on every
        in-place mutation, so it cheaply distinguishes "alias" from "stale copy".
        A bias loaded under ``torch.inference_mode`` has no version counter;
        copy it once outside that mode so subsequent mutations remain visible.
        """
        bias = getattr(self, "bias", None)
        if bias is None or bias.device.type == "meta":
            return None
        if bias.is_inference():
            with torch.inference_mode(False), torch.no_grad():
                bias = bias.to(device=bias.device, copy=True)
                self.bias = bias
        return int(bias._version)

    def _normalize_inference_metadata(self) -> None:
        """Make metadata captured by the native handle observable after edits.

        ``LinearEXL3`` unpacks ``su``/``sv`` into separate sign vectors when it
        is built. Inference tensors have no version counter, so an in-place edit
        to those packed fields would otherwise keep the old vectors alive.
        Rebind only the small metadata buffers as normal, versioned tensors;
        the packed trellis remains aliased by the native handle and is never
        duplicated here.
        """
        for name in self._exl3_buffer_names:
            if name in ("trellis", "bias"):
                continue
            tensor = getattr(self, name, None)
            if tensor is not None and tensor.device.type != "meta" and tensor.is_inference():
                with torch.inference_mode(False), torch.no_grad():
                    setattr(self, name, tensor.to(device=tensor.device, copy=True))

    def _current_signature(self) -> tuple[Any, ...]:
        trellis = getattr(self, "trellis", None)
        if trellis is None or trellis.device.type == "meta":
            return ("meta",)

        self._normalize_inference_metadata()
        bias_version = self._bias_version()
        # The declared code is part of the identity: the torch helper checks the FITQ marker against it.
        signature: list[Any] = [str(trellis.device), (getattr(self, "tensor_storage", None) or {}).get("codebook")]
        for buffer_name in self._exl3_buffer_names:
            tensor = getattr(self, buffer_name, None)
            if tensor is None:
                signature.append(None)
                continue
            try:
                version = None if tensor.is_inference() else tensor._version
            except RuntimeError:
                version = None
            signature.append((
                tensor.data_ptr(),
                tuple(tensor.shape),
                str(tensor.dtype),
                version,
            ))
        # Only the padded path copies the bias, so only that path needs liveness.
        signature.append(bias_version)
        return tuple(signature)

    def _drop_inner(self) -> None:
        if self._inner is not None:
            try:
                self._inner.unload()
            except Exception:
                # `_drop_inner` runs during teardown and `_apply`; cleanup must stay best-effort.
                pass
        self._inner = None
        self._inner_signature = None
        self._torch_inner = None
        self._torch_inner_signature = None

    def clear_weight_cache(self) -> None:
        """Release derived handles after an unversioned external tensor edit."""
        self._drop_inner()

    def _stored_features(self) -> tuple[int, int]:
        """Infer storage geometry; architecture dimensions remain logical."""
        trellis = getattr(self, "trellis", None)
        fitq = stored_codebook(self).marker_suffix == "fitq"
        if fitq and trellis is not None and trellis.ndim == 2 and trellis.dtype == torch.uint8:
            outputs, inputs = int(trellis.shape[0]), int(trellis.shape[1])
        elif trellis is not None and trellis.ndim == 3:
            inputs, outputs = int(trellis.shape[0]) * 16, int(trellis.shape[1]) * 16
        else:
            raise ValueError(f"EXL3 module `{self.name}` has invalid trellis geometry")
        padded_outputs = ((self.out_features + 127) // 128) * 128
        if (inputs != self.in_features or outputs not in (self.out_features, padded_outputs)
                or outputs < self.out_features):
            raise ValueError(f"EXL3 module `{self.name}` storage differs from logical dimensions")
        # FITQ sign records are [width / R, R] (they carry the rotation block width R); the classic ones are flat.
        flat = not fitq
        for suffix, expected in (("suh", inputs), ("svh", outputs)):
            scale = getattr(self, suffix, None)
            if scale is not None and (scale.numel() != expected or scale.ndim != (1 if flat else 2)):
                raise ValueError(f"EXL3 module `{self.name}` has invalid {suffix} geometry")
        return inputs, outputs

    def _coerce_buffer_dtypes(self) -> None:
        """Restore the dtypes the EXL3 kernels require after a model-wide cast.

        ``nn.Module._apply`` converts every floating-point buffer to the target
        model dtype, so loading a bf16 checkpoint turns the unpacked sign vectors
        ``suh``/``svh`` into bf16. ``LinearEXL3`` asserts they are ``torch.half``
        because the Hadamard kernels are typed for fp16, which made a bf16 load
        fail with ``AssertionError: suh is wrong datatype``. The packed ``su``/``sv``
        are int16 and are untouched by the cast.
        """
        for buffer_name in ("suh", "svh"):
            tensor = getattr(self, buffer_name, None)
            if tensor is not None and tensor.is_floating_point() and tensor.dtype != torch.half:
                setattr(self, buffer_name, tensor.half())

    def _validate_fitq(self, *, allow_meta: bool = False):
        """The code of a valid MC-FITQ buffer set, None when the buffers belong to another codebook.

        Either `fitq` or `fitq_srow` selects FITQ (``stored_codebook``), so a set that lost its marker is
        refused by the central validator instead of being decoded with another codebook.
        Metadata export may explicitly allow meta buffers; runtime validation may not."""
        if stored_codebook(self).marker_suffix != "fitq":
            return None
        from ..exllamav3.modules.quant.exl3_lib.fitq import storage_rotation, validate_fitq_tensors

        tensors = {key: getattr(self, key, None) for key in self._exl3_buffer_names}
        return validate_fitq_tensors(tensors, name=self.name, allow_meta=allow_meta,
                                     declared=self.tensor_storage.get("codebook"),
                                     rotation=storage_rotation(self.tensor_storage))

    def _ensure_inner(self) -> "LinearEXL3":
        trellis = getattr(self, "trellis", None)
        if trellis is None:
            raise RuntimeError(f"EXL3 module `{self.name}` is missing `trellis`.")
        if trellis.device.type == "meta":
            raise RuntimeError(f"EXL3 module `{self.name}` has not been materialized from checkpoint tensors yet.")
        # Checked on the stored tensors, before any device refusal or dtype coercion.
        if self._validate_fitq() is not None:
            raise NotImplementedError(
                f"EXL3 module `{self.name}` uses the FITQ codebook, which the native EXL3 GEMM kernels do not "
                "decode; load it with the torch EXL3 backend."
            )
        if stored_codebook(self).name == "mul1" and int(trellis.shape[-1]) in (24, 40, 56):
            raise NotImplementedError(
                f"EXL3 module `{self.name}` uses half-rate MUL1 ({int(trellis.shape[-1]) / 16.0:g} bpw), "
                "which the native EXL3 GEMM kernels do not decode; load it with the torch EXL3 backend."
            )
        if int(trellis.shape[-1]) % 16 != 0:
            raise ValueError(f"EXL3 module `{self.name}` has invalid trellis width {int(trellis.shape[-1])}")
        self.validate_device(trellis.device)
        self._coerce_buffer_dtypes()

        from ..exllamav3.modules.quant.exl3 import LinearEXL3

        signature = self._current_signature()
        if self._inner is not None and signature == self._inner_signature:
            return self._inner

        self._drop_inner()
        stored_inputs, stored_outputs = self._stored_features()
        bias = getattr(self, "bias", None)
        if bias is not None and stored_outputs != self.out_features:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(f"EXL3 module `{self.name}` has invalid logical bias geometry")
            bias = torch.nn.functional.pad(bias, (0, stored_outputs - self.out_features))
        self._inner = LinearEXL3(
            config=None,
            in_features=stored_inputs,
            out_features=stored_outputs,
            scale=None,
            su=getattr(self, "su", None),
            sv=getattr(self, "sv", None),
            suh=getattr(self, "suh", None),
            svh=getattr(self, "svh", None),
            trellis=trellis,
            mcg=getattr(self, "mcg", None),
            mul1=getattr(self, "mul1", None),
            bias=bias,
            out_dtype=self.out_dtype,
            transformers_fix=True,
            key=self.name,
        )
        self._inner_signature = signature
        return self._inner

    def _ensure_torch_inner(self):
        """Build the bounded FP32 reconstruction path for wide inputs."""
        from .exllamav3_torch import ExllamaV3TorchLinear

        signature = self._current_signature()
        if (
            self._torch_inner is not None
            and signature == self._torch_inner_signature
        ):
            return self._torch_inner

        tensors = {
            name: getattr(self, name, None)
            for name in self._exl3_buffer_names
        }
        torch_inner = ExllamaV3TorchLinear(
            in_features=self.in_features,
            out_features=self.out_features,
            name=self.name,
            tensors=tensors,
            out_dtype=self.out_dtype,
            # The declared code too: 32- and 48-int16 FITQ tiles are shared by several codes, so the BF16 / FP32
            # forward must check the marker against the storage map like every other path.
            tensor_storage=self.tensor_storage,
        )
        # This helper borrows our checkpoint buffers. Registering it as a child
        # would serialize the same packed tensors twice and make strict reload
        # depend on whether a wide-input forward has run. _apply and
        # clear_weight_cache explicitly discard it before its buffers can move.
        object.__setattr__(self, "_torch_inner", torch_inner)
        self._torch_inner_signature = signature
        return torch_inner

    def post_init(self) -> None:
        self._drop_inner()
        self._coerce_buffer_dtypes()
        if getattr(self, "trellis", None) is not None and self.trellis.device.type != "meta":
            self._ensure_inner()

    def _apply(self, fn, recurse=True):
        self._drop_inner()
        result = apply_keeping_row_scales(self, super()._apply, fn, recurse)
        self._coerce_buffer_dtypes()
        return result

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        if input_dtype != torch.float16:
            return self._ensure_torch_inner().forward(x)

        inner = self._ensure_inner()
        runtime_dtype = torch.float16
        result = inner.forward(
            x.to(dtype=runtime_dtype),
            {},
            out_dtype=runtime_dtype,
        )
        return result[..., :self.out_features].to(input_dtype)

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
        }
        trellis = getattr(self, "trellis", None)
        fitq_code = self._validate_fitq(allow_meta=True)
        if trellis is not None:
            # FITQ and half-rate MUL1 tiles use 16 * rate int16 (24/40/56 for 1.5/2.5/3.5 bpw).
            if fitq_code is not None:
                entry["bits_per_weight"] = fitq_code.rate
            elif stored_codebook(self).name == "mul1" and int(trellis.shape[-1]) in (24, 40, 56):
                entry["bits_per_weight"] = int(trellis.shape[-1]) / 16.0
            else:
                entry["bits_per_weight"] = int(trellis.shape[-1] // 16)

        mcg_multiplier = self._multiplier_value("mcg")
        if mcg_multiplier is not None:
            entry["mcg_multiplier"] = mcg_multiplier

        mul1_multiplier = self._multiplier_value("mul1")
        if mul1_multiplier is not None:
            entry["mul1_multiplier"] = mul1_multiplier

        if fitq_code is not None:
            from ..exllamav3.modules.quant.exl3_lib.fitq import fitq_rotation, rotation_record

            entry["codebook"] = fitq_code.name
            entry["rotation"] = rotation_record(fitq_rotation({"suh": self.suh, "svh": self.svh}))

        return entry
