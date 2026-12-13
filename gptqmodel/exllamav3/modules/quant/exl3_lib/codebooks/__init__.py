# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""EXL3 codebook registry.

``quantize_exl3`` takes ``quant_args["codebook"] = "<name>"`` and looks the
codebook up here. A new codebook is one module in this package that calls
``register`` and one import below.
"""

# The built-in codebooks register themselves on import, in this order.
from . import inst3, mcg, mul1, fitq, fitq_split_exp  # noqa: F401
from .base import Codebook, ScalePlan, TileWorkspace
from .registry import (
    codebook_for_quant_args,
    codebook_for_tensors,
    codebook_names,
    codebook_tensor_suffixes,
    get_codebook,
    register,
)


__all__ = [
    "Codebook",
    "ScalePlan",
    "TileWorkspace",
    "codebook_for_quant_args",
    "codebook_for_tensors",
    "codebook_names",
    "codebook_tensor_suffixes",
    "get_codebook",
    "register",
]
