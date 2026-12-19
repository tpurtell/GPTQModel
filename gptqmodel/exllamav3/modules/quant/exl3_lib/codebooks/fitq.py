# SPDX-License-Identifier: Apache-2.0

"""FITQ in the MC tensor layout: marker ``fitq`` (the code id), one fp16 row scale per output feature in
``fitq_srow``, and sign records ``suh`` [in / R_in, R_in] / ``svh`` [out / R_out, R_out] that carry the matrix's
rotation block widths (``states_rotation``). One codebook, ``fitq``, reads and writes it:

- It decodes every stored FITQ code by its marker: SyAv t2 / t2p5 / t3, the Q codes q2k2 / q2k3 / q3k2 / q3k3,
  split t4 / t6 / q4k6, the stream-order codes q3k2p5 / q2k3p5 / q3k4p5 / q3k5 / q3k5p5 and plain8 (``fitq.CODES_BY_ID``).
- It encodes FITQp (``fitq.FITQP_CODES``): q3k2, q3k2p5 and q3k3 at 2, 2.5 and 3 bits, q2k3p5, t4, q3k4p5,
  q3k5, q3k5p5, q4k6 and plain8.
  ``suh`` holds the input signs, or with ``fitq_input_scales`` signs times input-channel scales. The other code tables (SyAv, Q2, t6)
  encode through ``fitq.quantize_fitq``'s ``codes`` argument.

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
    codes = fitq.FITQP_CODES

    def supports(self, bits) -> bool:
        return not isinstance(bits, bool) and isinstance(bits, (int, float)) and bits in self.codes

    def code(self, bits) -> str:
        return fitq.code_for_width(bits, self.codes).name

    def marker(self, bits) -> tuple[str, int]:
        return (self.marker_suffix, fitq.code_for_width(bits, self.codes).code_id)

    def tile_width(self, bits) -> int:
        """int16 per packed tile (16 * rate; q3k2p5: 40, q2k3p5: 56)."""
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

    def quantize_many(self, entries: list, return_weight_q: bool, *, verbose: bool = False,
                      max_batch: int | None = None) -> list:
        """Several matrices at once (``quantize_exl3_many``), bit-identical to :meth:`quantize` on each."""
        kwargs = {"codes": self.codes}
        if max_batch is not None:
            kwargs["max_batch"] = max_batch
        return fitq.quantize_fitq_many(entries, return_weight_q, verbose = verbose, **kwargs)


FITQ = register(FitqCodebook())
