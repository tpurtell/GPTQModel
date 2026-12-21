# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# Portions of this file are adapted from turboderp-org/exllamav3.
# Credits: TurboDerp / ExLlamaV3 contributors.

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import torch

from ..utils.cpp import (
    TorchOpsJitExtension,
    _jit_cxx_standard,
    cuda_include_paths_with_fallback,
    default_jit_cflags,
    default_jit_cuda_cflags,
    default_torch_ops_build_root,
)
from .util.arch_list import maybe_set_arch_list_env


extension_name = "gptqmodel_exllamav3_ops"
verbose = str(os.environ.get("GPTQMODEL_EXT_VERBOSE", "")).strip().lower() not in {"", "0", "false", "off", "no"}
ext_debug = str(os.environ.get("GPTQMODEL_EXT_DEBUG", "")).strip().lower() in {"1", "true", "on", "yes"}
windows = os.name == "nt"


def _find_msvc() -> str | None:
    program_files_x64 = os.environ["ProgramW6432"]
    program_files_x86 = os.environ["ProgramFiles(x86)"]
    msvc_dirs = [
        a + "\\Microsoft Visual Studio\\" + b + "\\" + c + "\\VC\\Tools\\MSVC\\"
        for b in ["2022", "2019", "2017"]
        for a in [program_files_x64, program_files_x86]
        for c in ["BuildTools", "Community", "Professional", "Enterprise", "Preview"]
    ]

    for msvc_dir in msvc_dirs:
        if not os.path.exists(msvc_dir):
            continue
        versions = sorted(os.listdir(msvc_dir), reverse=True)
        for version in versions:
            compiler_dir = msvc_dir + version + "\\bin\\Hostx64\\x64"
            if os.path.exists(compiler_dir) and os.path.exists(compiler_dir + "\\cl.exe"):
                return compiler_dir
    return None


def _ensure_windows_compiler() -> None:
    if not windows:
        return

    import subprocess

    try:
        subprocess.check_output(["where", "/Q", "cl"])
    except subprocess.CalledProcessError:
        cl_path = _find_msvc()
        if cl_path:
            if verbose:
                print(" -- Injected compiler path:", cl_path)
            os.environ["path"] += ";" + cl_path
        else:
            print(" !! Unable to find cl.exe; EXL3 compilation will probably fail", file=sys.stderr)


def _source_root() -> Path:
    return Path(__file__).resolve().parents[2] / "gptqmodel_ext" / "exllamav3"


def _source_files() -> list[str]:
    sources_dir = _source_root()
    source_files = [
        "bindings.cpp",
        "hadamard.cpp",
        "hgemm.cu",
        "libtorch/linear.cpp",
        "quant/comp_units/exl3_comp_unit_1.cu",
        "quant/comp_units/exl3_comp_unit_2.cu",
        "quant/comp_units/exl3_comp_unit_3.cu",
        "quant/comp_units/exl3_comp_unit_4.cu",
        "quant/comp_units/exl3_comp_unit_5.cu",
        "quant/comp_units/exl3_comp_unit_6.cu",
        "quant/comp_units/exl3_comp_unit_7.cu",
        "quant/comp_units/exl3_comp_unit_8.cu",
        "quant/exl3_devctx.cu",
        "quant/exl3_gemm.cu",
        "quant/exl3_kernel_map.cu",
        "quant/fitq_beam.cu",
        "quant/fitq_split_beam.cu",
        "quant/fitq_pmsplit.cu",
        "quant/fitq_plain8.cu",
        "quant/fitq_decode.cu",
        "quant/fitq_fwht.cu",
        "quant/fitq_ozaki.cu",
        "quant/fitq_q2_l24.cu",
        "quant/fitq_v4.cu",
        "quant/fitq2_v4.cu",
        "quant/fitq2_v8.cu",
        "quant/fitq2_v16.cu",
        "quant/fitq2_lowbit.cu",
        "quant/hadamard.cu",
        "quant/pack.cu",
        "quant/quantize.cu",
        "quant/reconstruct.cu",
        "quant/util.cu",
    ]
    return [str((sources_dir / path).resolve()) for path in source_files]


def _exllamav3_required_cuda_headers() -> tuple[str, ...]:
    return ("cusparse.h",)


def _exllamav3_include_paths() -> list[str]:
    return cuda_include_paths_with_fallback(
        [str(_source_root())],
        required_header_names=_exllamav3_required_cuda_headers(),
    )


def _extra_cflags() -> list[str]:
    if windows:
        flags = ["/O2", f"/std:{_jit_cxx_standard()}"]
    else:
        flags = default_jit_cflags(opt_level="O2")

    if ext_debug:
        if windows:
            flags.append("/Zi")
        else:
            flags.extend(["-ftime-report", "-DTORCH_USE_CUDA_DSA"])
    return flags


def _extra_cuda_cflags() -> list[str]:
    flags = default_jit_cuda_cflags(
        opt_level="O2",
        include_abi=not windows,
        include_lineinfo=True,
    )
    if torch.version.hip:
        flags.append("-DHIPBLAS_USE_HIP_HALF")
    return flags


def _extra_ldflags() -> list[str]:
    if not windows:
        return []
    flags = ["cublas.lib"]
    if sys.base_prefix != sys.prefix:
        flags.append(f"/LIBPATH:{os.path.join(sys.base_prefix, 'libs')}")
    return flags


def _prepare_build_env() -> None:
    _ensure_windows_compiler()
    maybe_set_arch_list_env()


# Shared singleton so EXL3 quantization and inference both reuse the same
# torch.ops cache and first-use build policy.
_EXLLAMAV3_TORCH_OPS_EXTENSION = TorchOpsJitExtension(
    name=extension_name,
    namespace="gptqmodel_exllamav3",
    required_ops=(
        "had_paley",
        "had_paley2",
        "quantize_tiles",
        "quantize_tiles_batch",
        "quantize_tiles_frac",
        "quantize_tiles_frac_batch",
        "pack_trellis",
        "unpack_trellis",
        "pack_trellis_frac",
        "unpack_trellis_frac",
        "pack_signs",
        "reconstruct",
        "reconstruct_frac",
        "had_r_128",
        "hgemm",
        "fitq_encode_pass",
        "fitq_encode_tiles",
        "fitq_encode_ldlq_block",
        "fitq_split_encode_tiles",
        "fitq_split_encode_ldlq_block",
        "fitq_split_encode_ldlq_block_packed",
        "fitq_q2_l24_encode_tiles",
        "fitq_q2_l24_encode_ldlq_block",
        "fitq_q2_l24_encode_ldlq_block_packed",
        "fitq_v4_encode_tiles",
        "fitq_v4_encode_ldlq_block",
        "fitq2_lowbit_encode_tiles",
        "fitq2_lowbit_encode_ldlq_block",
        "fitq2_lowbit_decode_rotated",
        "fitq_decode_rotated",
        "fitq_plain8_block",
        "fitq_plain8_block_batch",
        "fitq_plain8_finalize_tile",
        "fitq_plain8_refit_reduce",
        "fitq_hessian_scale_diag_f64",
        "fitq_hessian_sym_cast_f32",
        "fitq_ozaki_slice_sym_g_i8",
        "fitq_ozaki_slice_refit_m_i8",
        "fitq_ozaki_int8_gemm_diags",
        "fitq_ozaki_refit_reduce",
        "bc_linear_exl3_run",
    ),
    sources=_source_files,
    build_root_env="GPTQMODEL_EXLLAMAV3_BUILD_ROOT",
    default_build_root=lambda: default_torch_ops_build_root("exllamav3"),
    display_name="ExLlamaV3",
    extra_cflags=_extra_cflags,
    extra_cuda_cflags=_extra_cuda_cflags,
    extra_include_paths=_exllamav3_include_paths,
    extra_ldflags=_extra_ldflags,
    force_rebuild_env="GPTQMODEL_EXLLAMAV3_FORCE_REBUILD",
    verbose_env="GPTQMODEL_EXT_VERBOSE",
    requires_cuda=True,
    python_abi_dependent=False,
)


def _extension_api():
    from gptqmodel import extension as extension_api

    return extension_api


def exllamav3_runtime_available() -> bool:
    _prepare_build_env()
    return _extension_api().is_available("exllamav3")


def exllamav3_runtime_error() -> str:
    extension_api = _extension_api()
    _prepare_build_env()
    if extension_api.is_available("exllamav3"):
        return ""
    return (
        extension_api.error("exllamav3")
        or "ExLlamaV3 CUDA runtime unavailable."
    )


def prewarm_exllamav3_extension() -> bool:
    _prepare_build_env()
    return _extension_api().load(name="exllamav3")["exllamav3"]


def _runtime_op(name: str):
    _prepare_build_env()
    return _extension_api().op("exllamav3", name)


class _BCLinearEXL3:
    """Preserve the old binding surface while dispatching through torch.ops."""

    def __init__(
        self,
        trellis: torch.Tensor,
        suh: torch.Tensor,
        svh: torch.Tensor,
        K: int,
        bias: Optional[torch.Tensor],
        mcg: bool,
        mul1: bool,
        xh: torch.Tensor,
    ):
        if not exllamav3_runtime_available():
            raise ModuleNotFoundError("ExLlamaV3 torch.ops kernels are not properly installed. Error: " + exllamav3_runtime_error())
        self.trellis = trellis
        self.suh = suh
        self.svh = svh
        self.K = int(K)
        self.bias = bias
        self.mcg = bool(mcg)
        self.mul1 = bool(mul1)
        self.xh = xh

    def run(self, x: torch.Tensor, y: torch.Tensor) -> None:
        _runtime_op("bc_linear_exl3_run")(
            self.trellis,
            self.suh,
            self.svh,
            self.K,
            self.bias,
            self.mcg,
            self.mul1,
            self.xh,
            x,
            y,
        )


class _ExllamaV3TorchOpsFacade:
    """Facade that mirrors the old pybind module API over torch.ops."""

    BC_LinearEXL3 = _BCLinearEXL3

    def had_paley(self, h: torch.Tensor) -> None:
        _runtime_op("had_paley")(h)

    def had_paley2(self, h: torch.Tensor) -> None:
        _runtime_op("had_paley2")(h)

    def quantize_tiles(
        self,
        input_tiles: torch.Tensor,
        output_tiles: torch.Tensor,
        output_indices: torch.Tensor,
        temp_costs: torch.Tensor,
        temp_edges: torch.Tensor,
        K: int,
        mcg: bool,
        mul1: bool,
    ) -> None:
        _runtime_op("quantize_tiles")(
            input_tiles,
            output_tiles,
            output_indices,
            temp_costs,
            temp_edges,
            int(K),
            bool(mcg),
            bool(mul1),
        )

    def quantize_tiles_batch(
        self,
        input_rows: torch.Tensor,
        output_rows: torch.Tensor,
        output_indices: torch.Tensor,
        temp_costs: torch.Tensor,
        temp_edges: torch.Tensor,
        status: torch.Tensor,
        K: int,
        mcg: bool,
        mul1: bool,
    ) -> None:
        _runtime_op("quantize_tiles_batch")(
            input_rows,
            output_rows,
            output_indices,
            temp_costs,
            temp_edges,
            status,
            int(K),
            bool(mcg),
            bool(mul1),
        )

    def quantize_tiles_frac(
        self,
        input_tiles: torch.Tensor,
        output_tiles: torch.Tensor,
        output_indices: torch.Tensor,
        temp_costs: torch.Tensor,
        temp_edges: torch.Tensor,
        ka: int,
        mask: int,
    ) -> None:
        _runtime_op("quantize_tiles_frac")(
            input_tiles,
            output_tiles,
            output_indices,
            temp_costs,
            temp_edges,
            int(ka),
            int(mask),
        )

    def quantize_tiles_frac_batch(
        self,
        input_rows: torch.Tensor,
        output_rows: torch.Tensor,
        output_indices: torch.Tensor,
        temp_costs: torch.Tensor,
        temp_edges: torch.Tensor,
        status: torch.Tensor,
        ka: int,
        mask: int,
    ) -> None:
        _runtime_op("quantize_tiles_frac_batch")(
            input_rows,
            output_rows,
            output_indices,
            temp_costs,
            temp_edges,
            status,
            int(ka),
            int(mask),
        )

    def pack_trellis(self, packed: torch.Tensor, unpacked: torch.Tensor, K: int) -> None:
        _runtime_op("pack_trellis")(packed, unpacked, int(K))

    def unpack_trellis(self, unpacked: torch.Tensor, packed: torch.Tensor, K: int) -> None:
        _runtime_op("unpack_trellis")(unpacked, packed, int(K))

    def pack_trellis_frac(self, packed: torch.Tensor, unpacked: torch.Tensor, ka: int, mask: int) -> None:
        _runtime_op("pack_trellis_frac")(packed, unpacked, int(ka), int(mask))

    def unpack_trellis_frac(self, unpacked: torch.Tensor, packed: torch.Tensor, ka: int, mask: int) -> None:
        _runtime_op("unpack_trellis_frac")(unpacked, packed, int(ka), int(mask))

    def pack_signs(self, packed: torch.Tensor, unpacked: torch.Tensor) -> None:
        _runtime_op("pack_signs")(packed, unpacked)

    def reconstruct(self, unpacked: torch.Tensor, packed: torch.Tensor, K: int, mcg: bool, mul1: bool) -> None:
        _runtime_op("reconstruct")(unpacked, packed, int(K), bool(mcg), bool(mul1))

    def reconstruct_frac(
        self,
        unpacked: torch.Tensor,
        packed: torch.Tensor,
        ka: int,
        mask: int,
        mcg: bool,
        mul1: bool,
    ) -> None:
        _runtime_op("reconstruct_frac")(unpacked, packed, int(ka), int(mask), bool(mcg), bool(mul1))

    def had_r_128(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        pre_scale: Optional[torch.Tensor],
        post_scale: Optional[torch.Tensor],
        scale: float,
    ) -> None:
        _runtime_op("had_r_128")(input, output, pre_scale, post_scale, float(scale))

    def fitq_encode_pass(
        self,
        X: torch.Tensor,
        cstart: torch.Tensor,
        cend: torch.Tensor,
        L: int,
        kS_c: int,
        f_bits: int,
        qmode: int,
        sc: int,
        delta: int,
        K: int,
        par0: int,
        fv: torch.Tensor,
        centre: float,
        unit: float,
        reference: bool = False,
    ):
        """One FITQ split-trellis beam pass (vendored pmsplit kernel; qmode 2, 3 or 4): returns (states, status)."""
        states, status = _runtime_op("fitq_encode_pass")(
            X, cstart, cend, int(L), int(kS_c), int(f_bits), int(qmode), int(sc), int(delta), int(K), int(par0),
            fv, float(centre), float(unit), bool(reference),
        )
        return states, status

    def fitq_encode_tiles(
        self,
        X: torch.Tensor,
        qmode: int,
        f_bits: int,
        sc: int,
        delta: int,
        K: int,
        fv: torch.Tensor,
        centre: float,
        unit: float,
    ):
        """Tail-biting FITQ Q3 / Q4 (qmode 3 / 4) split-trellis encode (fused two-pass class-list kernel): returns
        (states, retry_idx)."""
        states, retry_idx = _runtime_op("fitq_encode_tiles")(
            X, int(qmode), int(f_bits), int(sc), int(delta), int(K), fv, float(centre), float(unit),
        )
        return states, retry_idx

    def fitq_encode_ldlq_block(
        self,
        b_w: torch.Tensor,
        comp: torch.Tensor,
        srow: torch.Tensor,
        b_q_out: torch.Tensor,
        diff_out: torch.Tensor,
        words_out: torch.Tensor,
        trellis_u32_out: torch.Tensor,
        status_acc: torch.Tensor,
        qmode: int,
        f_bits: int,
        sc: int,
        delta: int,
        K: int,
        fv: torch.Tensor,
        centre: float,
        unit: float,
    ) -> None:
        """Zero-sync fused two-pass FITQ LDLQ 16-row block quantizer."""
        _runtime_op("fitq_encode_ldlq_block")(
            b_w, comp, srow, b_q_out, diff_out, words_out, trellis_u32_out, status_acc,
            int(qmode), int(f_bits), int(sc), int(delta), int(K), fv, float(centre), float(unit),
        )

    def fitq_split_encode_tiles(
        self,
        X: torch.Tensor,
        qmode: int,
        f_bits: int,
        sc: int,
        delta: int,
        K: int,
        fv: torch.Tensor,
        centre: float,
        unit: float,
    ):
        """Experimental tail-biting FITQ Q2/Q3 split-trellis encode (bit-packing kept separate): returns (states, retry_idx)."""
        states, retry_idx = _runtime_op("fitq_split_encode_tiles")(
            X, int(qmode), int(f_bits), int(sc), int(delta), int(K), fv, float(centre), float(unit),
        )
        return states, retry_idx

    def fitq_split_encode_ldlq_block(
        self,
        b_w: torch.Tensor,
        comp: torch.Tensor,
        srow: torch.Tensor,
        b_q_out: torch.Tensor,
        diff_out: torch.Tensor,
        states_out: torch.Tensor,
        status_acc: torch.Tensor,
        qmode: int,
        f_bits: int,
        sc: int,
        delta: int,
        K: int,
        fv: torch.Tensor,
        centre: float,
        unit: float,
    ) -> None:
        """Experimental zero-sync fused two-pass FITQ Q2/Q3 LDLQ 16-row block quantizer outputting raw states."""
        _runtime_op("fitq_split_encode_ldlq_block")(
            b_w, comp, srow, b_q_out, diff_out, states_out, status_acc,
            int(qmode), int(f_bits), int(sc), int(delta), int(K), fv, float(centre), float(unit),
        )

    def fitq_split_encode_ldlq_block_packed(
        self,
        b_w: torch.Tensor,
        comp: torch.Tensor,
        srow: torch.Tensor,
        b_q_out: torch.Tensor,
        diff_out: torch.Tensor,
        trellis_u32_out: torch.Tensor,
        status_acc: torch.Tensor,
        qmode: int,
        f_bits: int,
        sc: int,
        delta: int,
        K: int,
        fv: torch.Tensor,
        centre: float,
        unit: float,
        pack_mode: int,
    ) -> None:
        """Zero-sync fused two-pass FITQ Q2/Q3 LDLQ 16-row block quantizer outputting packed tile words."""
        _runtime_op("fitq_split_encode_ldlq_block_packed")(
            b_w, comp, srow, b_q_out, diff_out, trellis_u32_out, status_acc,
            int(qmode), int(f_bits), int(sc), int(delta), int(K), fv, float(centre), float(unit), int(pack_mode),
        )

    def fitq_q2_l24_encode_tiles(self, X: torch.Tensor, f_bits: int, sc: int, delta: int, K: int, centre: float,
                                 unit: float, exact: bool = False):
        """Tail-biting encode with the Q2 split code of 24-bit windows and 6 coarse bits per step (see
        quant/fitq_q2_l24.cuh): returns (states, status)."""
        states, status = _runtime_op("fitq_q2_l24_encode_tiles")(
            X, int(f_bits), int(sc), int(delta), int(K), float(centre), float(unit), bool(exact))
        return states, status

    def fitq_q2_l24_encode_ldlq_block(self, b_w: torch.Tensor, comp: torch.Tensor, srow: torch.Tensor,
                                      b_q_out: torch.Tensor, diff_out: torch.Tensor, states_out: torch.Tensor,
                                      status_acc: torch.Tensor, f_bits: int, sc: int, delta: int, K: int, centre: float,
                                      unit: float) -> None:
        """One 16-row LDLQ block of the same code (see quant/fitq_q2_l24.cuh)."""
        _runtime_op("fitq_q2_l24_encode_ldlq_block")(
            b_w, comp, srow, b_q_out, diff_out, states_out, status_acc, int(f_bits), int(sc), int(delta), int(K),
            float(centre), float(unit))

    def fitq_q2_l24_encode_ldlq_block_packed(self, b_w: torch.Tensor, comp: torch.Tensor, srow: torch.Tensor,
                                             b_q_out: torch.Tensor, diff_out: torch.Tensor, trellis_u32_out: torch.Tensor,
                                             status_acc: torch.Tensor, f_bits: int, sc: int, delta: int, K: int,
                                             centre: float, unit: float) -> None:
        """One 16-row LDLQ block of q2_l24 packing stream-order tile words directly."""
        _runtime_op("fitq_q2_l24_encode_ldlq_block_packed")(
            b_w, comp, srow, b_q_out, diff_out, trellis_u32_out, status_acc, int(f_bits), int(sc), int(delta), int(K),
            float(centre), float(unit))

    def fitq_v4_encode_tiles(self, X: torch.Tensor, L: int, kS: int, f_bits: int, sc: int, delta: int, K: int,
                             centre: float, unit: float, exact: bool = False):
        """Tail-biting encode with a Q3 split code of 10 coarse bits per step or a 24-bit window (see quant/fitq_v4.cuh):
        returns (states, status)."""
        states, status = _runtime_op("fitq_v4_encode_tiles")(
            X, int(L), int(kS), int(f_bits), int(sc), int(delta), int(K), float(centre), float(unit), bool(exact))
        return states, status

    def fitq2_lowbit_encode_tiles(self, X: torch.Tensor, mode: int, V: int, L: int, kS: int, max_c: int, K: int,
                                  centre: float, unit: float, exact: bool = False):
        """Tail-biting encode with a FITQ 2.0 code below 2 bits (see quant/fitq2_lowbit.cuh): returns (states, status)."""
        states, status = _runtime_op("fitq2_lowbit_encode_tiles")(
            X, int(mode), int(V), int(L), int(kS), int(max_c), int(K), float(centre), float(unit), bool(exact))
        return states, status

    def fitq2_lowbit_encode_ldlq_block(self, b_w: torch.Tensor, comp: torch.Tensor, srow: torch.Tensor,
                                       b_q_out: torch.Tensor, diff_out: torch.Tensor, trellis_u32_out: torch.Tensor,
                                       status_acc: torch.Tensor, mode: int, V: int, L: int, kS: int, max_c: int,
                                       K: int, centre: float, unit: float) -> None:
        """Zero-sync fused 16-row LDLQ block encoder for FITQ 2.0 low-bit codes outputting packed tile words."""
        _runtime_op("fitq2_lowbit_encode_ldlq_block")(
            b_w, comp, srow, b_q_out, diff_out, trellis_u32_out, status_acc,
            int(mode), int(V), int(L), int(kS), int(max_c), int(K), float(centre), float(unit))

    def fitq2_lowbit_decode_rotated(self, trellis: torch.Tensor, srow: torch.Tensor, mode: int, V: int,
                                    L_bits: int, kS: int, sc: int, centre: float, unit: float) -> torch.Tensor:
        """Fused CUDA decoder for FITQ 2.0 low-bit codes returning rotated fp32 weights [in, out]."""
        return _runtime_op("fitq2_lowbit_decode_rotated")(
            trellis, srow, int(mode), int(V), int(L_bits), int(kS), int(sc), float(centre), float(unit))

    def fitq_v4_encode_ldlq_block(self, b_w: torch.Tensor, comp: torch.Tensor, srow: torch.Tensor,
                                  b_q_out: torch.Tensor, diff_out: torch.Tensor, trellis_u32_out: torch.Tensor,
                                  status_acc: torch.Tensor, L: int, kS: int, f_bits: int, sc: int, delta: int,
                                  K: int, centre: float, unit: float) -> None:
        """Zero-sync fused 16-row LDLQ block encoder for V4 stream codes outputting packed tile words."""
        _runtime_op("fitq_v4_encode_ldlq_block")(
            b_w, comp, srow, b_q_out, diff_out, trellis_u32_out, status_acc,
            int(L), int(kS), int(f_bits), int(sc), int(delta), int(K), float(centre), float(unit))

    def fitq_decode_rotated(self, trellis: torch.Tensor, srow: torch.Tensor, layout: int, qmode: int,
                            L_bits: int, kS: int, f_bits: int, sc: int, delta: int,
                            centre: float, unit: float) -> torch.Tensor:
        """Fused CUDA decoder for FITQ trellis codes returning rotated fp32 weights [in, out]."""
        return _runtime_op("fitq_decode_rotated")(
            trellis, srow, int(layout), int(qmode), int(L_bits), int(kS),
            int(f_bits), int(sc), int(delta), float(centre), float(unit))

    def fitq_plain8_block(
        self,
        W: torch.Tensor,
        s: torch.Tensor,
        U: torch.Tensor | None,
        u8: torch.Tensor,
        Q: torch.Tensor | None,
        E: torch.Tensor | None,
        i1: int,
        i2: int,
    ) -> None:
        """One lazy block of FITQ plain8's column loop for every row (see quant/fitq_plain8.cuh)."""
        has_u = U is not None
        empty = W.new_empty((0,))
        _runtime_op("fitq_plain8_block")(
            W, s, U if has_u else empty, u8, Q if Q is not None else empty, E if has_u else empty,
            int(i1), int(i2), has_u,
        )

    def fitq_plain8_block_batch(
        self,
        W: torch.Tensor,
        s: torch.Tensor,
        U_unique: torch.Tensor | None,
        u_idx: torch.Tensor | None,
        u8: torch.Tensor,
        Q: torch.Tensor | None,
        E: torch.Tensor | None,
        i1: int,
        i2: int,
    ) -> None:
        """Batched lazy block of FITQ plain8 across M matrices sharing deduplicated U_unique."""
        has_u = U_unique is not None
        empty = W.new_empty((0,))
        empty_i = torch.empty((0,), dtype=torch.int32, device=W.device)
        _runtime_op("fitq_plain8_block_batch")(
            W, s, U_unique if has_u else empty, u_idx if has_u else empty_i,
            u8, Q if Q is not None else empty, E if has_u else empty, int(i1), int(i2), has_u,
        )

    def fitq_plain8_finalize_tile(
        self,
        u8: torch.Tensor,
        s: torch.Tensor,
        weight_q_out: torch.Tensor,
        q_out: torch.Tensor,
    ) -> None:
        """Fused flip + dequant + FITQ 2.0 raw row-major uint8 [M, n_out, n_in] pack for M plain8 matrices."""
        _runtime_op("fitq_plain8_finalize_tile")(u8, s, weight_q_out, q_out)

    def fitq_plain8_refit_reduce(
        self,
        qH: torch.Tensor,
        W_ref: torch.Tensor,
        u8: torch.Tensor,
        s: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Certified fused FP64 row-scale refit reduction for FITQ 2.0 plain8 (returns s_out, ambig_cnt, ambig_idx)."""
        s_out, ambig_cnt, ambig_idx = _runtime_op("fitq_plain8_refit_reduce")(qH, W_ref, u8, s)
        return s_out, ambig_cnt, ambig_idx

    def fitq_hessian_scale_diag_f64(
        self,
        H_in: torch.Tensor,
        su_in: torch.Tensor,
        reg_addend: float,
        out_f64: torch.Tensor,
    ) -> None:
        """Fused fp32->fp64 Hessian sign conjugation + diagonal regularization."""
        _runtime_op("fitq_hessian_scale_diag_f64")(H_in, su_in, float(reg_addend), out_f64)

    def fitq_hessian_sym_cast_f32(
        self,
        H_f64: torch.Tensor,
        H_out_f32: torch.Tensor,
    ) -> torch.Tensor:
        """Fused fp64 Hessian symmetrization, max symmetry error reduction, and fp32 cast."""
        return _runtime_op("fitq_hessian_sym_cast_f32")(H_f64, H_out_f32)

    def fitq_ozaki_slice_sym_g_i8(
        self,
        H_fp32: torch.Tensor,
        reg_addend: float,
        num_slices: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused undamped symmetric Hessian G -> Base-254 int8 slices [S, k, k] + row power-of-2 scales [k]."""
        slices, scale = _runtime_op("fitq_ozaki_slice_sym_g_i8")(H_fp32, float(reg_addend), int(num_slices))
        return slices, scale

    def fitq_ozaki_slice_refit_m_i8(
        self,
        W_batch: torch.Tensor,
        B_batch: torch.Tensor,
        G_scale: torch.Tensor,
        num_slices: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Column-coalesced batched refit slicer -> transposed [S, 2*MN, k] int8 slices + col scales + error bounds."""
        slices, scale, x_gs, w_gs = _runtime_op("fitq_ozaki_slice_refit_m_i8")(
            W_batch, B_batch, G_scale, int(num_slices))
        return slices, scale, x_gs, w_gs

    def fitq_ozaki_int8_gemm_diags(
        self,
        A_slices: torch.Tensor,
        B_slices: torch.Tensor,
        max_diag: int,
        trans_b: int,
    ) -> torch.Tensor:
        """INT8 Tensor-Core diagonal GEMM sums [max_diag+1, M, N] int32."""
        return _runtime_op("fitq_ozaki_int8_gemm_diags")(A_slices, B_slices, int(max_diag), int(trans_b))

    def fitq_ozaki_refit_reduce(
        self,
        W_batch: torch.Tensor,
        B_batch: torch.Tensor,
        diag_i32: torch.Tensor,
        G_scale: torch.Tensor,
        M_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused Ozaki diagonal reconstruction + refit dot products (e, g, a) + absolute sums."""
        res = _runtime_op("fitq_ozaki_refit_reduce")(W_batch, B_batch, diag_i32, G_scale, M_scale)
        return res[0], res[1], res[2], res[3], res[4], res[5]

    def hgemm(self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
        _runtime_op("hgemm")(a, b, c)


exllamav3_ext = _ExllamaV3TorchOpsFacade()


__all__ = [
    "exllamav3_ext",
    "exllamav3_runtime_available",
    "exllamav3_runtime_error",
    "prewarm_exllamav3_extension",
]
