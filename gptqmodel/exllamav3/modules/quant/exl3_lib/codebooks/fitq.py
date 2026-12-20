# SPDX-License-Identifier: Apache-2.0

"""FITQ in the MC tensor layout: marker ``fitq`` (the code id), one fp32 row scale per output feature in
``fitq_srow``, and sign records ``suh`` [in / R_in, R_in] / ``svh`` [out / R_out, R_out] that carry the matrix's
rotation block widths (``states_rotation``). One codebook, ``fitq``, reads and writes it:

- It encodes FITQp (``fitq.FITQP_CODES``): fq0p5, fq0p75, fq1, fq1p25, fq1p5, fq1p75, fq2, q3k2p5, fq3, q2k3p5, t4,
  q3k4p5, q3k5, q3k5p5, q4k6 and plain8 at 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6 and 8
  bits, and decodes each by its marker (``fitq.CODES_BY_ID``).
  ``suh`` holds the input signs alone (+-1; FITQ has no input-channel scales).

The code math, encoders and the reference decode are in ``exl3_lib/fitq.py``, ``exl3_lib/fitq_q.py`` and
``exl3_lib/fitq_stream.py``; the storage contract is docs/exl3-fitq-layout.md.
FITQ runs its own quantizer body (its row scale and 64-step tile streams do not fit the shared 256-state tile
encoder) on the shared Hessian helpers, sign streams, rotation and block LDLQ feedback.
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
    states_rotation = True

    def supports(self, bits) -> bool:
        return not isinstance(bits, bool) and isinstance(bits, (int, float)) and bits in fitq.FITQP_CODES

    def code(self, bits) -> str:
        return fitq.code_for_width(bits).name

    def marker(self, bits) -> tuple[str, int]:
        return (self.marker_suffix, fitq.code_for_width(bits).code_id)

    def tile_width(self, bits) -> int:
        """int16 per packed tile (16 * rate; q3k2p5: 40, q2k3p5: 56)."""
        return fitq.code_for_width(bits).tile_width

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

    def quantize_many(self, entries: list, return_weight_q: bool, *, verbose: bool = False,
                      max_batch: int | None = None) -> list:
        """Several matrices at once (``quantize_exl3_many``), bit-identical to :meth:`quantize` on each."""
        if max_batch is not None:
            return fitq.quantize_fitq_many(entries, return_weight_q, verbose = verbose, max_batch = max_batch)
        return fitq.quantize_fitq_many(entries, return_weight_q, verbose = verbose)


FITQ = register(FitqCodebook())
