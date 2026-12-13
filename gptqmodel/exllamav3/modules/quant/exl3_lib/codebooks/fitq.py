# SPDX-License-Identifier: Apache-2.0

"""FITQ t2 / t2p5 / t3 / t4 / t6 / plain8 in the MC tensor layout: marker ``fitq`` (the code id:
K for an integer rate, 25 for t2p5) and one fp16 row scale per output feature in ``fitq_srow``.

The code math, the split-trellis encoder, plain8 and the reference decode are
in ``exl3_lib/fitq.py``; the storage contract is docs/exl3-fitq-layout.md.
FITQ runs its own quantizer body (its row scale and 64-step tile streams do not
fit the shared 256-state tile encoder) on the shared Hessian helpers, sign
streams, rotation and block LDLQ feedback.
"""

from __future__ import annotations

import torch

from .. import fitq
from .base import Codebook, TileWorkspace
from .registry import register


class FitqCodebook(Codebook):
    name = "fitq"
    marker_suffix = "fitq"
    extra_suffixes = ("fitq_srow",)
    marker_values = frozenset(fitq.CODE_IDS.values())

    def supports(self, bits) -> bool:
        return not isinstance(bits, bool) and isinstance(bits, (int, float)) and bits in fitq.CODEBOOK_NAMES

    def code(self, bits) -> str:
        return fitq.codebook_name(bits)

    def marker(self, bits) -> tuple[str, int]:
        return (self.marker_suffix, fitq.code_id(bits))

    def tile_width(self, bits) -> int:
        """int16 per packed tile (16 * rate; t2p5: 40)."""
        return fitq.tile_width(bits)

    def encode_tiles(
        self,
        tiles: torch.Tensor,
        bits: int,
        workspace: TileWorkspace,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("FITQ encodes 64-step trellis streams inside its own quantize()")

    def reconstruct(
        self,
        tensors: dict[str, torch.Tensor],
        *,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return fitq.reconstruct_fitq_tensors(tensors, device = device, dtype = dtype)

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
            return fitq.quantize_fitq(weight, H_data, quant_args, return_weight_q, verbose = verbose, pb = pb,
                                      swap_to_device = swap_to_device, save_reg = save_reg)

    def quantize_many(self, entries: list, return_weight_q: bool, *, verbose: bool = False) -> list:
        """Several matrices at once (``quantize_exl3_many``), bit-identical to :meth:`quantize` on each."""
        return fitq.quantize_fitq_many(entries, return_weight_q, verbose = verbose)


FITQ = register(FitqCodebook())
