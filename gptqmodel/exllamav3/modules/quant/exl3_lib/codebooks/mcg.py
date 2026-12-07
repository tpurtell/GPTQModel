# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""MCG: multiplicative congruential state -> value code, marker ``mcg``."""

from .registry import register
from .trellis import TrellisCodebook


MCG_MULTIPLIER = 0xCBAC1FED

MCG = register(TrellisCodebook("mcg", multiplier = MCG_MULTIPLIER, kernel_mcg = True, kernel_mul1 = False))
