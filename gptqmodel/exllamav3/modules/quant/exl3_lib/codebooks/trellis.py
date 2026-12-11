# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
#
# Portions of this file are adapted from turboderp-org/exllamav3.
# Credits: TurboDerp / ExLlamaV3 contributors.

"""The 16-bit-state tail-biting trellis codes (3INST, MCG, MUL1).

All three share the ``quantize.cu`` tile encoder and the ``reconstruct.cu``
decoder; they differ only in the state -> value function, which the kernels
select with their ``mcg`` / ``mul1`` flags.
"""

from __future__ import annotations

import torch

from .base import Codebook, TileWorkspace


class TrellisCodebook(Codebook):
    def __init__(self, name: str, *, multiplier: int | None, kernel_mcg: bool, kernel_mul1: bool):
        self.name = name
        self.marker_suffix = None if multiplier is None else name
        self.multiplier = multiplier
        self.kernel_mcg = kernel_mcg
        self.kernel_mul1 = kernel_mul1

    def supports(self, bits: int) -> bool:
        return not isinstance(bits, bool) and bits in range(1, 9)

    def marker(self, bits: int) -> tuple[str, int] | None:
        # The multipliers are locked, so the value is never read at inference;
        # the tensor's presence selects the codebook per individual tensor.
        return None if self.multiplier is None else (self.marker_suffix, self.multiplier)

    def encode_tiles(
        self,
        tiles: torch.Tensor,
        bits: int,
        workspace: TileWorkspace,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from .. import quantize as shared

        shared._quantize_tiles_with_workspace(
            tiles, workspace.values, workspace.indices, bits, self.kernel_mcg, self.kernel_mul1
        )
        return workspace.values, workspace.indices

    def quantize_many(self, entries: list, return_weight_q: bool, *, verbose: bool = False) -> list:
        """Several matrices at once (``quantize_exl3_many``), bit-identical to :meth:`quantize` on each:
        the shared body with the block LDLQ of compatible matrices in lockstep."""
        from .. import quantize as shared

        return shared.quantize_trellis_many(entries, return_weight_q, verbose = verbose)

    def reconstruct(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        from .. import quantize as shared

        trellis = tensors["trellis"]
        suh = tensors["suh"]
        svh = tensors["svh"]
        if (
            trellis.ndim != 3
            or suh.ndim != 1
            or svh.ndim != 1
            or suh.numel() != trellis.shape[0] * 16
            or svh.numel() != trellis.shape[1] * 16
            or trellis.shape[-1] % 16
        ):
            raise ValueError("EXL3 reconstruction received inconsistent tensor geometry")
        K = int(trellis.shape[-1] // 16)
        if K < 1 or K > 8:
            raise ValueError(f"EXL3 reconstruction received invalid K={K}")

        target = torch.device(device)
        packed = trellis.to(device=target, non_blocking=True).contiguous()
        reconstructed = torch.empty(
            (suh.numel(), svh.numel()),
            dtype=torch.float16,
            device=target,
        )
        shared.ext.reconstruct(reconstructed, packed, K, self.kernel_mcg, self.kernel_mul1)
        reconstructed = shared.preapply_had_l(reconstructed, shared.had_k)
        reconstructed *= suh.to(device=target, dtype=torch.float16).unsqueeze(1)
        reconstructed = shared.preapply_had_r(reconstructed, shared.had_n)
        reconstructed *= svh.to(device=target, dtype=torch.float16).unsqueeze(0)
        return reconstructed.to(dtype=dtype)
