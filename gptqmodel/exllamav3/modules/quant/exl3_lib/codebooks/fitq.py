# SPDX-License-Identifier: Apache-2.0

"""FITQ in the MC tensor layout: marker ``fitq`` (the code id) and one fp16 row scale per output feature in
``fitq_srow``. Two codebooks write it:

- ``fitq`` is FITQp: q3k2 and q3k3 at 2 and 3 bits, t2p5, t4, t6 and plain8, with input-channel scales in ``suh``.
  It also owns the ids of the SyAv t2 and t3 codes that earlier versions wrote at 2 and 3 bits (decode only).
- ``fitqq2`` writes the Q2 codes q2k2 and q2k3.

Every stored code decodes by its marker, whichever codebook wrote it. The code math, encoders and the reference
decode are in ``exl3_lib/fitq.py`` and ``exl3_lib/fitq_q.py``; the storage contract is docs/exl3-fitq-layout.md.
FITQ runs its own quantizer body (its row scale and 64-step tile streams do not fit the shared 256-state tile
encoder) on the shared Hessian helpers, sign streams, rotation and block LDLQ feedback.
"""

from __future__ import annotations

import torch

from .. import fitq
from .base import Codebook, TileWorkspace
from .registry import register


class _FitqFamily(Codebook):
    marker_suffix = "fitq"
    extra_suffixes = ("fitq_srow",)
    codes: dict

    def supports(self, bits) -> bool:
        return not isinstance(bits, bool) and isinstance(bits, (int, float)) and bits in self.codes

    def code(self, bits) -> str:
        return fitq.code_for_width(bits, self.codes).name

    def marker(self, bits) -> tuple[str, int]:
        return (self.marker_suffix, fitq.code_for_width(bits, self.codes).code_id)

    def tile_width(self, bits) -> int:
        """int16 per packed tile (16 * rate; t2p5: 40)."""
        return fitq.code_for_width(bits, self.codes).tile_width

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
                                      codes = self.codes, swap_to_device = swap_to_device, save_reg = save_reg)

    def quantize_many(self, entries: list, return_weight_q: bool, *, verbose: bool = False) -> list:
        """Several matrices at once (``quantize_exl3_many``), bit-identical to :meth:`quantize` on each."""
        return fitq.quantize_fitq_many(entries, return_weight_q, verbose = verbose, codes = self.codes)


class FitqCodebook(_FitqFamily):
    name = "fitq"
    codes = fitq.FITQP_CODES
    marker_values = frozenset({code.code_id for code in fitq.FITQP_CODES.values()}
                              | {fitq.SYAV_CODES["t2"].code_id, fitq.SYAV_CODES["t3"].code_id})


class FitqQ2Codebook(_FitqFamily):
    name = "fitqq2"
    codes = fitq.Q2_CODES
    marker_values = frozenset(code.code_id for code in fitq.Q2_CODES.values())


FITQ = register(FitqCodebook())
FITQQ2 = register(FitqQ2Codebook())
