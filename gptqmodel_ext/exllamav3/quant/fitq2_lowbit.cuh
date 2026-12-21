// SPDX-License-Identifier: Apache-2.0
// Host entry points of the fused FITQ 2.0 encoders of the codes below 2 bits: fq0p5 / fq0p75 (16 values per step,
// fitq2_v16.cu), fq1 / fq1p25 / fq1p5 (8 values per step, fitq2_v8.cu) and fq1p75 (Q2 with 7 coarse bits per 4-value step,
// fitq2_v4.cu). Every one runs both tail-biting passes with one start and has its own exact kernel on the same stream.
#pragma once

#include <vector>
#include <ATen/Tensor.h>

// Tail-biting encode of targets X [B, 256 / V, V] (CUDA fp32, contiguous) with the code of FITQ 2.0 value-function mode
// `mode` (FORMAT_2_DEV.md section 2.1: 1 Q2, 16 U4_V8, 17 V16_TERN, 19 V16_LIN), window L, kS coarse bits per step and
// largest coarse value max_c: {states [B, 256 / V] int64 (the coarse states), status [B] int32}. Status 0 = encoded,
// -999999 = non-finite targets, other values = no finite path. `exact` runs the exact kernel on every tile.
std::vector<at::Tensor> fitq2_lowbit_encode_tiles(
    at::Tensor X, int64_t mode, int64_t V, int64_t L, int64_t kS, int64_t max_c, int64_t K, double centre, double unit,
    bool exact);

std::vector<at::Tensor> fitq2_v16_encode_tiles(
    at::Tensor X, int64_t mode, int64_t L, int64_t kS_c, int64_t max_c, int64_t K, double centre, double unit, bool exact);
std::vector<at::Tensor> fitq2_v8_encode_tiles(
    at::Tensor X, int64_t mode, int64_t L, int64_t kS_c, int64_t max_c, int64_t K, double centre, double unit, bool exact);
std::vector<at::Tensor> fitq2_v4_encode_tiles(
    at::Tensor X, int64_t mode, int64_t L, int64_t kS_c, int64_t max_c, int64_t K, double centre, double unit, bool exact);

void fitq2_v16_encode_tiles_ptr(
    const float* x_ptr, torch::Device device, int64_t B, int64_t nsteps, int64_t mode, int64_t L, int64_t kS_c,
    int64_t max_c, int64_t K, double centre, double unit, bool exact, int64_t* states_out, int32_t* stat_out);
void fitq2_v8_encode_tiles_ptr(
    const float* x_ptr, torch::Device device, int64_t B, int64_t nsteps, int64_t mode, int64_t L, int64_t kS_c,
    int64_t max_c, int64_t K, double centre, double unit, bool exact, int64_t* states_out, int32_t* stat_out);
void fitq2_v4_encode_tiles_ptr(
    const float* x_ptr, torch::Device device, int64_t B, int64_t nsteps, int64_t mode, int64_t L, int64_t kS_c,
    int64_t max_c, int64_t K, double centre, double unit, bool exact, int64_t* states_out, int32_t* stat_out);

void fitq2_lowbit_encode_ldlq_block(
    at::Tensor b_w, at::Tensor comp, at::Tensor srow, at::Tensor b_q_out, at::Tensor diff_out,
    at::Tensor trellis_u32_out, at::Tensor status_acc,
    int64_t mode, int64_t V, int64_t L, int64_t kS, int64_t max_c, int64_t K, double centre, double unit);

at::Tensor fitq2_lowbit_decode_rotated(
    at::Tensor trellis, at::Tensor srow,
    int64_t mode, int64_t V, int64_t L_bits, int64_t kS, int64_t sc, double centre, double unit);
