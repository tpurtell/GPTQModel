# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The EXL3 codebook plugin interface.

A codebook owns everything that differs between EXL3 codes: the tile encoder,
the scale policy, the tensors it adds to a packed set and the decode of that
set. The Hessian capture and transform, the sign streams, the Hadamard
rotation, regularization and block LDLQ are shared and live in ``quantize.py``.

This module must stay import-light: it is imported by configuration and
checkpoint code that must not initialize the CUDA extension.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch


class TileWorkspace(NamedTuple):
    """Caller-owned output buffers for one :meth:`Codebook.encode_tiles` call."""

    values: torch.Tensor   # reconstructed tile values, written in place
    indices: torch.Tensor  # encoded tile indices, written in place


@dataclass(frozen=True)
class ScalePlan:
    """How the shared regularization scales a matrix for one codebook.

    ``out_scales``: ``None`` leaves the per-output scale decision to the
    caller's ``apply_out_scales`` request (auto by input-energy skew when that
    is ``None`` too); ``True`` / ``False`` fixes it for this codebook on every
    path, including the uncalibrated fallback and an all-zero matrix.
    ``global_scale_search``: run the golden-section global scale search.
    """

    out_scales: bool | None = None
    global_scale_search: bool = True


class Codebook:
    """One EXL3 codebook. Subclass, instantiate, and pass to ``register``."""

    #: Registry key and the value of ``quant_args["codebook"]``.
    name: str
    #: Suffix of the scalar int32 tensor that marks this codebook in a packed
    #: tensor set, or ``None`` for the one codebook that has no marker.
    marker_suffix: str | None = None
    #: Suffixes of the other tensors this codebook adds to a packed set.
    extra_suffixes: tuple[str, ...] = ()
    #: Whether each matrix states its rotation: ``quant_args["rotation"]`` (the input and output Hadamard block
    #: widths) is required, and the sign records are ``[width / R, R]``, carrying the block width. False: the
    #: classic layout, flat ``[width]`` signs that imply 128 x 128 (no rotation argument taken).
    states_rotation: bool = False

    def supports(self, bits: int) -> bool:
        """Whether this codebook can encode ``bits`` bits per weight."""
        raise NotImplementedError

    def code(self, bits: int) -> str:
        """The code name at ``bits``, as recorded in tensor-storage metadata."""
        return self.name

    def marker(self, bits: int) -> tuple[str, int] | None:
        """The ``(suffix, uint32 value)`` marker written at ``bits``."""
        raise NotImplementedError

    def marker_tensors(self, bits: int) -> dict[str, torch.Tensor]:
        """The marker as a packed tensor. Safetensors has no uint32, so the
        value is stored as the int32 with the same bits."""
        marker = self.marker(bits)
        if marker is None:
            return {}
        suffix, value = marker
        return {suffix: torch.tensor(value, dtype = torch.uint32).view(torch.int)}

    def encode_tiles(
        self,
        tiles: torch.Tensor,
        bits: int,
        workspace: TileWorkspace,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``tiles`` (float32 ``[tiles, 256]``, tensor-core order) into
        ``workspace`` and return ``(values, indices)``."""
        raise NotImplementedError

    def scales(self, weight_r: torch.Tensor, bits: int) -> ScalePlan:
        """The scale policy for one matrix."""
        return ScalePlan()

    def extra_tensors(self, state: dict) -> dict[str, torch.Tensor]:
        """Packed tensors beyond ``trellis`` / ``suh`` / ``svh`` and the
        marker. ``state`` holds ``bits``, ``su``, ``sv``, ``apply_out_scales``,
        ``g_scale`` and ``q_fallback`` from the shared quantizer body."""
        return {}

    def reconstruct(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Decode a packed tensor set to the runtime weight ``[in, out]``.
        This is the weight the next calibration stage sees."""
        raise NotImplementedError

    def quantize(
        self,
        weight: torch.Tensor,
        H_data: dict,
        quant_args: dict,
        return_weight_q: bool,
        *,
        progress_str: str | None = None,
        verbose: bool = False,
        swap_to_device: torch.device | None = None,
        save_reg: str | None = None,
    ):
        """Quantize one matrix; called by ``quantize_exl3`` on the worker's
        quantization stream with the host reservation held.

        The default is the shared EXL3 body, which calls back into
        :meth:`scales`, :meth:`encode_tiles`, :meth:`marker_tensors` and
        :meth:`extra_tensors`. A codebook whose encoder is not a 256-state tile
        encoder overrides this and reuses the shared Hessian helpers itself.
        Returns ``(weight_q or None, proxy_err, packed tensors)``.
        """
        from .. import quantize as shared

        return shared._quantize_exl3_body(
            weight,
            H_data,
            quant_args,
            return_weight_q,
            progress_str = progress_str,
            verbose = verbose,
            swap_to_device = swap_to_device,
            save_reg = save_reg,
        )
