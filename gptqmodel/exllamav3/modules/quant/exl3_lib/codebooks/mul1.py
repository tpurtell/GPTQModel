# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""MUL1: single-multiply state -> value code, marker ``mul1``."""

from .registry import register
from .trellis import EXL3_HALF_RATE_BITS, TrellisCodebook


MUL1_MULTIPLIER = 0x83DCD12D

MUL1 = register(
    TrellisCodebook(
        "mul1",
        multiplier = MUL1_MULTIPLIER,
        kernel_mcg = False,
        kernel_mul1 = True,
        supported_half_rates = EXL3_HALF_RATE_BITS,
    )
)
