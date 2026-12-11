// SPDX-License-Identifier: Apache-2.0
// Host entry point of the FITQ plain8 lazy-block kernel (fitq_plain8.cu).
#pragma once

#include <ATen/Tensor.h>

// One lazy block (columns i1..i2) of fitq.ldlq_plain8's column loop for every row at once, op for op:
//   u = clamp(round(w / s) + 128, 1, 255), q = s * (u - 128), then, with U, e = (w - q) / U[j, j] and the
//   rest of the block's row updated as w[c] -= e * U[j, c] (one rounded product, one rounded difference).
// W [rows, cols] fp32 is read (the block's start values), never written; s [rows, 1] fp32 row scales;
// U [cols, cols] fp32 the upper inverse factor (ignored without has_u); u8 [rows, cols] uint8 and Q [rows, cols]
// fp32 receive the block's columns; E [rows, i2 - i1] fp32 the block's scaled errors (with has_u).
void fitq_plain8_block(
    at::Tensor W,
    at::Tensor s,
    at::Tensor U,
    at::Tensor u8,
    at::Tensor Q,
    at::Tensor E,
    int64_t i1,
    int64_t i2,
    bool has_u);
