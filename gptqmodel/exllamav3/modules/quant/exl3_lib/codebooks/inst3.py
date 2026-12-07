# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""3INST: the original EXL3 code. It writes no marker tensor."""

from .registry import register
from .trellis import TrellisCodebook


INST3 = register(TrellisCodebook("3inst", multiplier = None, kernel_mcg = False, kernel_mul1 = False))
