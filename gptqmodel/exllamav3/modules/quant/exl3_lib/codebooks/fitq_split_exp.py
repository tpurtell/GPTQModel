# SPDX-License-Identifier: Apache-2.0

"""Experimental FITQ Q2 (`fitqq2`) and Q3 (`fitqq3`) split-codebook plugins (2-bit and 3-bit).

Both codebooks share the ``fitq`` marker and ``fitq_srow`` row-scale tensor with shipped FITQ,
disambiguated by disjoint marker code ids:
  - ``fitqq2``: K=2 -> 1022 (``fitq_q2k2``), K=3 -> 1023 (``fitq_q2k3``)
  - ``fitqq3``: K=2 -> 1032 (``fitq_q3k2``), K=3 -> 1033 (``fitq_q3k3``)
"""

from __future__ import annotations

import torch

from .. import fitq_split_exp as exp
from .base import Codebook, TileWorkspace
from .registry import register


class _FitqSplitExpCodebook(Codebook):
    marker_suffix = "fitq"
    extra_suffixes = ("fitq_srow",)
    value_family: str

    def supports(self, bits) -> bool:
        return not isinstance(bits, bool) and isinstance(bits, int) and bits in (2, 3)

    def code(self, bits: int) -> str:
        if not self.supports(bits):
            raise ValueError(f"{self.name} does not support {bits!r} bits")
        return exp.CODE_NAMES_BY_FAMILY[self.value_family][bits]

    def marker(self, bits: int) -> tuple[str, int]:
        if not self.supports(bits):
            raise ValueError(f"{self.name} does not support {bits!r} bits")
        return (self.marker_suffix, exp.CODE_IDS_BY_FAMILY[self.value_family][bits])

    def tile_width(self, bits: int) -> int:
        if not self.supports(bits):
            raise ValueError(f"{self.name} does not support {bits!r} bits")
        return 16 * int(bits)

    def encode_tiles(
        self,
        tiles: torch.Tensor,
        bits: int,
        workspace: TileWorkspace,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError(f"{self.name} encodes 64-step split-trellis streams inside quantize()")

    def reconstruct(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return exp.reconstruct_split_exp_tensors(
            tensors, device=device, dtype=dtype, expected_value=self.value_family
        )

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
        from .. import quantize as shared

        progress_text = None if not progress_str else progress_str.replace("<step>", "Quantizing")
        with shared.ProgressBar(progress_text, weight.shape[0] // 16) as pb:
            return exp.quantize_fitq_split_exp(
                weight,
                H_data,
                quant_args,
                return_weight_q,
                verbose=verbose,
                pb=pb,
                expected_value=self.value_family,
                swap_to_device=swap_to_device,
                save_reg=save_reg,
            )

    def quantize_many(self, entries: list, return_weight_q: bool, *, verbose: bool = False) -> list:
        return exp.quantize_fitq_split_exp_many(
            entries, return_weight_q, verbose=verbose, expected_value=self.value_family
        )


class FitqQ2Codebook(_FitqSplitExpCodebook):
    name = "fitqq2"
    value_family = "q2"
    marker_values = frozenset(exp.CODE_IDS_BY_FAMILY["q2"].values())


class FitqQ3Codebook(_FitqSplitExpCodebook):
    name = "fitqq3"
    value_family = "q3"
    marker_values = frozenset(exp.CODE_IDS_BY_FAMILY["q3"].values())


FITQQ2 = register(FitqQ2Codebook())
FITQQ3 = register(FitqQ3Codebook())
