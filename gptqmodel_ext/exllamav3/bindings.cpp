#include <cuda_fp16.h>

#include <optional>
#include <torch/extension.h>
#include <torch/library.h>

#include "hadamard.h"
#include "hgemm.cuh"

#include "quant/quantize.cuh"
#include "quant/pack.cuh"
#include "quant/reconstruct.cuh"
#include "quant/hadamard.cuh"
#include "quant/fitq_pmsplit.cuh"
#include "quant/fitq_beam.cuh"
#include "quant/fitq_split_beam.cuh"
#include "quant/fitq_syav.cuh"
#include "quant/fitq_q2_l24.cuh"
#include "quant/fitq_v4.cuh"
#include "quant/fitq_plain8.cuh"
#include "quant/fitq_decode.cuh"
#include "quant/fitq_fwht.cuh"
#include "quant/fitq_ozaki.cuh"

#include "libtorch/linear.h"

namespace
{

void had_paley_wrapper(torch::Tensor& h)
{
    had_paley(h);
}

void had_paley2_wrapper(torch::Tensor& h)
{
    had_paley2(h);
}

void quantize_tiles_wrapper(
    torch::Tensor input_tiles,
    torch::Tensor& output_tiles,
    torch::Tensor& output_indices,
    torch::Tensor& temp_costs,
    torch::Tensor& temp_edges,
    int64_t K,
    bool mcg,
    bool mul1
)
{
    quantize_tiles(input_tiles, output_tiles, output_indices, temp_costs, temp_edges, static_cast<int>(K), mcg, mul1);
}

void quantize_tiles_batch_wrapper(
    torch::Tensor input_rows,
    torch::Tensor& output_rows,
    torch::Tensor& output_indices,
    torch::Tensor& temp_costs,
    torch::Tensor& temp_edges,
    torch::Tensor& status,
    int64_t K,
    bool mcg,
    bool mul1
)
{
    quantize_tiles_batch(input_rows, output_rows, output_indices, temp_costs, temp_edges, status,
                         static_cast<int>(K), mcg, mul1);
}

void quantize_tiles_frac_wrapper(
    torch::Tensor input_tiles,
    torch::Tensor& output_tiles,
    torch::Tensor& output_indices,
    torch::Tensor& temp_costs,
    torch::Tensor& temp_edges,
    int64_t ka,
    int64_t mask
)
{
    quantize_tiles_frac(input_tiles, output_tiles, output_indices, temp_costs, temp_edges,
                        static_cast<int>(ka), mask);
}

void quantize_tiles_frac_batch_wrapper(
    torch::Tensor input_rows,
    torch::Tensor& output_rows,
    torch::Tensor& output_indices,
    torch::Tensor& temp_costs,
    torch::Tensor& temp_edges,
    torch::Tensor& status,
    int64_t ka,
    int64_t mask
)
{
    quantize_tiles_frac_batch(input_rows, output_rows, output_indices, temp_costs, temp_edges, status,
                              static_cast<int>(ka), mask);
}

void pack_trellis_wrapper(torch::Tensor& packed, torch::Tensor unpacked, int64_t K)
{
    pack_trellis(packed, unpacked, K);
}

void unpack_trellis_wrapper(torch::Tensor& unpacked, torch::Tensor packed, int64_t K)
{
    unpack_trellis(unpacked, packed, K);
}

void pack_trellis_frac_wrapper(torch::Tensor& packed, torch::Tensor unpacked, int64_t ka, int64_t mask)
{
    pack_trellis_frac(packed, unpacked, static_cast<int>(ka), mask);
}

void unpack_trellis_frac_wrapper(torch::Tensor& unpacked, torch::Tensor packed, int64_t ka, int64_t mask)
{
    unpack_trellis_frac(unpacked, packed, static_cast<int>(ka), mask);
}

void pack_signs_wrapper(torch::Tensor& packed, torch::Tensor unpacked)
{
    pack_signs(packed, unpacked);
}

void reconstruct_wrapper(torch::Tensor& unpacked, torch::Tensor packed, int64_t K, bool mcg, bool mul1)
{
    reconstruct(unpacked, packed, K, mcg, mul1);
}

void reconstruct_frac_wrapper(
    torch::Tensor& unpacked,
    torch::Tensor packed,
    int64_t ka,
    int64_t mask,
    bool mcg,
    bool mul1
)
{
    reconstruct_frac(unpacked, packed, static_cast<int>(ka), mask, mcg, mul1);
}

void had_r_128_wrapper(
    torch::Tensor input,
    torch::Tensor& output,
    std::optional<torch::Tensor> pre_scale_opt,
    std::optional<torch::Tensor> post_scale_opt,
    double scale
)
{
    const c10::optional<at::Tensor> pre_scale = pre_scale_opt.has_value() ? c10::optional<at::Tensor>(pre_scale_opt.value()) : c10::nullopt;
    const c10::optional<at::Tensor> post_scale = post_scale_opt.has_value() ? c10::optional<at::Tensor>(post_scale_opt.value()) : c10::nullopt;
    had_r_128(input, output, pre_scale, post_scale, static_cast<float>(scale));
}

void hgemm_wrapper(torch::Tensor a, torch::Tensor b, torch::Tensor& c)
{
    hgemm(a, b, c);
}

void bc_linear_exl3_run_wrapper(
    torch::Tensor trellis,
    torch::Tensor suh,
    torch::Tensor svh,
    int64_t K,
    std::optional<torch::Tensor> bias_opt,
    bool mcg,
    bool mul1,
    torch::Tensor& xh,
    torch::Tensor x,
    torch::Tensor& y
)
{
    const c10::optional<at::Tensor> bias = bias_opt.has_value() ? c10::optional<at::Tensor>(bias_opt.value()) : c10::nullopt;
    bc_linear_exl3_run(trellis, suh, svh, K, bias, mcg, mul1, xh, x, y);
}

std::vector<torch::Tensor> fitq_encode_pass_wrapper(
    torch::Tensor X,
    torch::Tensor cstart,
    torch::Tensor cend,
    int64_t L,
    int64_t kS_c,
    int64_t f_bits,
    int64_t qmode,
    int64_t sc,
    int64_t delta,
    int64_t K,
    int64_t par0,
    torch::Tensor fv,
    double centre,
    double unit,
    bool reference
)
{
    return fitq_pmsplit_encode_pass(X, cstart, cend, L, kS_c, f_bits, qmode, sc, delta, K, par0, fv, centre, unit, reference);
}

std::vector<torch::Tensor> fitq_encode_tiles_wrapper(
    torch::Tensor X,
    int64_t qmode,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t K,
    torch::Tensor fv,
    double centre,
    double unit
)
{
    return fitq_beam_encode_tiles(X, qmode, f_bits, sc, delta, K, fv, centre, unit);
}

void fitq_encode_ldlq_block_wrapper(
    torch::Tensor b_w,
    torch::Tensor comp,
    torch::Tensor srow,
    torch::Tensor b_q_out,
    torch::Tensor diff_out,
    torch::Tensor words_out,
    torch::Tensor trellis_u32_out,
    torch::Tensor status_acc,
    int64_t qmode,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t K,
    torch::Tensor fv,
    double centre,
    double unit
)
{
    fitq_beam_encode_ldlq_block(
        b_w, comp, srow, b_q_out, diff_out, words_out, trellis_u32_out, status_acc,
        qmode, f_bits, sc, delta, K, fv, centre, unit);
}

std::vector<torch::Tensor> fitq_split_encode_tiles_wrapper(
    torch::Tensor X,
    int64_t qmode,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t K,
    torch::Tensor fv,
    double centre,
    double unit
)
{
    return fitq_split_encode_tiles(X, qmode, f_bits, sc, delta, K, fv, centre, unit);
}

void fitq_split_encode_ldlq_block_wrapper(
    torch::Tensor b_w,
    torch::Tensor comp,
    torch::Tensor srow,
    torch::Tensor b_q_out,
    torch::Tensor diff_out,
    torch::Tensor states_out,
    torch::Tensor status_acc,
    int64_t qmode,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    int64_t K,
    torch::Tensor fv,
    double centre,
    double unit
)
{
    fitq_split_encode_ldlq_block(
        b_w, comp, srow, b_q_out, diff_out, states_out, status_acc,
        qmode, f_bits, sc, delta, K, fv, centre, unit);
}

std::vector<torch::Tensor> fitq_syav_encode_tiles_wrapper(
    torch::Tensor X,
    int64_t kS,
    int64_t K,
    int64_t C0,
    int64_t C1,
    torch::Tensor fv,
    double centre,
    double unit
)
{
    return fitq_syav_encode_tiles(X, kS, K, C0, C1, fv, centre, unit);
}

void fitq_plain8_block_wrapper(
    torch::Tensor W,
    torch::Tensor s,
    torch::Tensor U,
    torch::Tensor u8,
    torch::Tensor Q,
    torch::Tensor E,
    int64_t i1,
    int64_t i2,
    bool has_u
)
{
    fitq_plain8_block(W, s, U, u8, Q, E, i1, i2, has_u);
}

void fitq_plain8_block_batch_wrapper(
    torch::Tensor W,
    torch::Tensor s,
    torch::Tensor U_unique,
    torch::Tensor u_idx,
    torch::Tensor u8,
    torch::Tensor Q,
    torch::Tensor E,
    int64_t i1,
    int64_t i2,
    bool has_u
)
{
    fitq_plain8_block_batch(W, s, U_unique, u_idx, u8, Q, E, i1, i2, has_u);
}

void fitq_plain8_finalize_tile_wrapper(
    torch::Tensor u8,
    torch::Tensor s,
    torch::Tensor weight_q_out,
    torch::Tensor trellis_out
)
{
    fitq_plain8_finalize_tile(u8, s, weight_q_out, trellis_out);
}

torch::Tensor fitq_plain8_refit_reduce_wrapper(
    torch::Tensor qH,
    torch::Tensor W_ref,
    torch::Tensor u8,
    torch::Tensor s
)
{
    return fitq_plain8_refit_reduce(qH, W_ref, u8, s);
}

torch::Tensor fitq_decode_rotated_wrapper(
    torch::Tensor trellis,
    torch::Tensor srow,
    int64_t layout,
    int64_t qmode,
    int64_t L_bits,
    int64_t kS,
    int64_t f_bits,
    int64_t sc,
    int64_t delta,
    double centre,
    double unit
)
{
    return fitq_decode_rotated(trellis, srow, layout, qmode, L_bits, kS, f_bits, sc, delta, centre, unit);
}

}  // namespace

TORCH_LIBRARY(gptqmodel_exllamav3, m)
{
    m.def("had_paley(Tensor(a!) h) -> ()");
    m.def("had_paley2(Tensor(a!) h) -> ()");
    m.def("quantize_tiles(Tensor input_tiles, Tensor(a!) output_tiles, Tensor(b!) output_indices, Tensor(c!) temp_costs, Tensor(d!) temp_edges, int K, bool mcg, bool mul1) -> ()");
    m.def("quantize_tiles_batch(Tensor input_rows, Tensor(a!) output_rows, Tensor(b!) output_indices, Tensor(c!) temp_costs, Tensor(d!) temp_edges, Tensor(e!) status, int K, bool mcg, bool mul1) -> ()");
    m.def("quantize_tiles_frac(Tensor input_tiles, Tensor(a!) output_tiles, Tensor(b!) output_indices, Tensor(c!) temp_costs, Tensor(d!) temp_edges, int ka, int mask) -> ()");
    m.def("quantize_tiles_frac_batch(Tensor input_rows, Tensor(a!) output_rows, Tensor(b!) output_indices, Tensor(c!) temp_costs, Tensor(d!) temp_edges, Tensor(e!) status, int ka, int mask) -> ()");
    m.def("pack_trellis(Tensor(a!) packed, Tensor unpacked, int K) -> ()");
    m.def("unpack_trellis(Tensor(a!) unpacked, Tensor packed, int K) -> ()");
    m.def("pack_trellis_frac(Tensor(a!) packed, Tensor unpacked, int ka, int mask) -> ()");
    m.def("unpack_trellis_frac(Tensor(a!) unpacked, Tensor packed, int ka, int mask) -> ()");
    m.def("pack_signs(Tensor(a!) packed, Tensor unpacked) -> ()");
    m.def("reconstruct(Tensor(a!) unpacked, Tensor packed, int K, bool mcg, bool mul1) -> ()");
    m.def("reconstruct_frac(Tensor(a!) unpacked, Tensor packed, int ka, int mask, bool mcg, bool mul1) -> ()");
    m.def("had_r_128(Tensor input, Tensor(a!) output, Tensor? pre_scale, Tensor? post_scale, float scale) -> ()");
    m.def("hgemm(Tensor a, Tensor b, Tensor(a!) c) -> ()");
    m.def("fitq_encode_pass(Tensor X, Tensor cstart, Tensor cend, int L, int kS_c, int f_bits, int qmode, int sc, int delta, int K, int par0, Tensor fv, float centre, float unit, bool reference) -> Tensor[]");
    m.def("fitq_encode_tiles(Tensor X, int qmode, int f_bits, int sc, int delta, int K, Tensor fv, float centre, float unit) -> Tensor[]");
    m.def("fitq_encode_ldlq_block(Tensor b_w, Tensor comp, Tensor srow, Tensor(a!) b_q_out, Tensor(b!) diff_out, Tensor(c!) words_out, Tensor(d!) trellis_u32_out, Tensor(e!) status_acc, int qmode, int f_bits, int sc, int delta, int K, Tensor fv, float centre, float unit) -> ()");
    m.def("fitq_split_encode_tiles(Tensor X, int qmode, int f_bits, int sc, int delta, int K, Tensor fv, float centre, float unit) -> Tensor[]");
    m.def("fitq_split_encode_ldlq_block(Tensor b_w, Tensor comp, Tensor srow, Tensor(a!) b_q_out, Tensor(b!) diff_out, Tensor(c!) states_out, Tensor(d!) status_acc, int qmode, int f_bits, int sc, int delta, int K, Tensor fv, float centre, float unit) -> ()");
    m.def("fitq_split_encode_ldlq_block_packed(Tensor b_w, Tensor comp, Tensor srow, Tensor(a!) b_q_out, Tensor(b!) diff_out, Tensor(c!) trellis_u32_out, Tensor(d!) status_acc, int qmode, int f_bits, int sc, int delta, int K, Tensor fv, float centre, float unit, int pack_mode) -> ()");
    m.def("fitq_syav_encode_tiles(Tensor X, int kS, int K, int C0, int C1, Tensor fv, float centre, float unit) -> Tensor[]");
    m.def("fitq_q2_l24_encode_tiles(Tensor X, int f_bits, int sc, int delta, int K, float centre, float unit, bool exact) -> Tensor[]");
    m.def("fitq_q2_l24_encode_ldlq_block(Tensor b_w, Tensor comp, Tensor srow, Tensor(a!) b_q_out, Tensor(b!) diff_out, Tensor(c!) states_out, Tensor(d!) status_acc, int f_bits, int sc, int delta, int K, float centre, float unit) -> ()");
    m.def("fitq_q2_l24_encode_ldlq_block_packed(Tensor b_w, Tensor comp, Tensor srow, Tensor(a!) b_q_out, Tensor(b!) diff_out, Tensor(c!) trellis_u32_out, Tensor(d!) status_acc, int f_bits, int sc, int delta, int K, float centre, float unit) -> ()");
    m.def("fitq_v4_encode_tiles(Tensor X, int L, int kS, int f_bits, int sc, int delta, int K, float centre, float unit, bool exact) -> Tensor[]");
    m.def("fitq_v4_encode_ldlq_block(Tensor b_w, Tensor comp, Tensor srow, Tensor(a!) b_q_out, Tensor(b!) diff_out, Tensor(c!) trellis_u32_out, Tensor(d!) status_acc, int L, int kS, int f_bits, int sc, int delta, int K, float centre, float unit) -> ()");
    m.def("fitq_decode_rotated(Tensor trellis, Tensor srow, int layout, int qmode, int L_bits, int kS, int f_bits, int sc, int delta, float centre, float unit) -> Tensor");
    m.def("fitq_plain8_block(Tensor W, Tensor s, Tensor U, Tensor(a!) u8, Tensor(b!) Q, Tensor(c!) E, int i1, int i2, bool has_u) -> ()");
    m.def("fitq_plain8_block_batch(Tensor W, Tensor s, Tensor U_unique, Tensor u_idx, Tensor(a!) u8, Tensor(b!) Q, Tensor(c!) E, int i1, int i2, bool has_u) -> ()");
    m.def("fitq_plain8_finalize_tile(Tensor u8, Tensor s, Tensor(a!) weight_q_out, Tensor(b!) trellis_out) -> ()");
    m.def("fitq_plain8_refit_reduce(Tensor qH, Tensor W_ref, Tensor u8, Tensor s) -> Tensor");
    m.def("fitq_hessian_scale_diag_f64(Tensor H_f32, Tensor su_f32, float reg_addend, Tensor(a!) out_f64) -> ()");
    m.def("fitq_hessian_sym_cast_f32(Tensor in_f64, Tensor(a!) H_f32_out) -> Tensor");
    m.def("fitq_ozaki_slice_sym_g_i8(Tensor H_fp32, float reg_addend, int num_slices) -> Tensor[]");
    m.def("fitq_ozaki_slice_refit_m_i8(Tensor W_batch_fp32, Tensor B_batch_fp32, Tensor G_scale_f64, int num_slices) -> Tensor[]");
    m.def("fitq_ozaki_int8_gemm_diags(Tensor A_slices_i8, Tensor B_slices_i8, int max_diag, int trans_b) -> Tensor");
    m.def("fitq_ozaki_refit_reduce(Tensor W_batch_fp32, Tensor B_batch_fp32, Tensor diag_i32, Tensor G_scale_f64, Tensor M_scale_f64) -> Tensor[]");
    m.def("fitq_ozaki_slice_f64_i8(Tensor X_f64, int scale_dim, int num_slices) -> Tensor[]");
    m.def("fitq_ozaki_accum_f64(Tensor diag_i32, Tensor row_scale_f64, Tensor col_scale_f64, Tensor(a!) out_f64, int sub_mode) -> ()");
    m.def("bc_linear_exl3_run(Tensor trellis, Tensor suh, Tensor svh, int K, Tensor? bias, bool mcg, bool mul1, Tensor(a!) xh, Tensor x, Tensor(b!) y) -> ()");
}

TORCH_LIBRARY_IMPL(gptqmodel_exllamav3, CPU, m)
{
    m.impl("had_paley", &had_paley_wrapper);
    m.impl("had_paley2", &had_paley2_wrapper);
}

TORCH_LIBRARY_IMPL(gptqmodel_exllamav3, CUDA, m)
{
    m.impl("quantize_tiles", &quantize_tiles_wrapper);
    m.impl("quantize_tiles_batch", &quantize_tiles_batch_wrapper);
    m.impl("quantize_tiles_frac", &quantize_tiles_frac_wrapper);
    m.impl("quantize_tiles_frac_batch", &quantize_tiles_frac_batch_wrapper);
    m.impl("pack_trellis", &pack_trellis_wrapper);
    m.impl("unpack_trellis", &unpack_trellis_wrapper);
    m.impl("pack_trellis_frac", &pack_trellis_frac_wrapper);
    m.impl("unpack_trellis_frac", &unpack_trellis_frac_wrapper);
    m.impl("pack_signs", &pack_signs_wrapper);
    m.impl("reconstruct", &reconstruct_wrapper);
    m.impl("reconstruct_frac", &reconstruct_frac_wrapper);
    m.impl("had_r_128", &had_r_128_wrapper);
    m.impl("hgemm", &hgemm_wrapper);
    m.impl("fitq_encode_pass", &fitq_encode_pass_wrapper);
    m.impl("fitq_encode_tiles", &fitq_encode_tiles_wrapper);
    m.impl("fitq_encode_ldlq_block", &fitq_encode_ldlq_block_wrapper);
    m.impl("fitq_split_encode_tiles", &fitq_split_encode_tiles_wrapper);
    m.impl("fitq_split_encode_ldlq_block", &fitq_split_encode_ldlq_block_wrapper);
    m.impl("fitq_split_encode_ldlq_block_packed", &fitq_split_encode_ldlq_block_packed);
    m.impl("fitq_syav_encode_tiles", &fitq_syav_encode_tiles_wrapper);
    m.impl("fitq_q2_l24_encode_tiles", &fitq_q2_l24_encode_tiles);
    m.impl("fitq_q2_l24_encode_ldlq_block", &fitq_q2_l24_encode_ldlq_block);
    m.impl("fitq_q2_l24_encode_ldlq_block_packed", &fitq_q2_l24_encode_ldlq_block_packed);
    m.impl("fitq_v4_encode_tiles", &fitq_v4_encode_tiles);
    m.impl("fitq_v4_encode_ldlq_block", &fitq_v4_encode_ldlq_block);
    m.impl("fitq_decode_rotated", &fitq_decode_rotated_wrapper);
    m.impl("fitq_plain8_block", &fitq_plain8_block_wrapper);
    m.impl("fitq_plain8_block_batch", &fitq_plain8_block_batch_wrapper);
    m.impl("fitq_plain8_finalize_tile", &fitq_plain8_finalize_tile_wrapper);
    m.impl("fitq_plain8_refit_reduce", &fitq_plain8_refit_reduce_wrapper);
    m.impl("fitq_hessian_scale_diag_f64", &fitq_hessian_scale_diag_f64);
    m.impl("fitq_hessian_sym_cast_f32", &fitq_hessian_sym_cast_f32);
    m.impl("fitq_ozaki_slice_sym_g_i8", &fitq_ozaki_slice_sym_g_i8);
    m.impl("fitq_ozaki_slice_refit_m_i8", &fitq_ozaki_slice_refit_m_i8);
    m.impl("fitq_ozaki_int8_gemm_diags", &fitq_ozaki_int8_gemm_diags);
    m.impl("fitq_ozaki_refit_reduce", &fitq_ozaki_refit_reduce);
    m.impl("fitq_ozaki_slice_f64_i8", &fitq_ozaki_slice_f64_i8);
    m.impl("fitq_ozaki_accum_f64", &fitq_ozaki_accum_f64);
    m.impl("bc_linear_exl3_run", &bc_linear_exl3_run_wrapper);
}
