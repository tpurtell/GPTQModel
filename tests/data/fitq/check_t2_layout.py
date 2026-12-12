# SPDX-License-Identifier: Apache-2.0
"""Compile the actual SyAv translation unit and reject unsupported t2 block widths.

Run python tests/data/fitq/check_t2_layout.py with CUDA PyTorch and nvcc.
This writes temporary objects only and needs no GPU.
"""
from pathlib import Path
import subprocess
import sysconfig
import tempfile

from torch.utils.cpp_extension import include_paths


def main():
    source = Path(__file__).resolve().parents[3] / "gptqmodel_ext/exllamav3/quant"
    includes = [source, sysconfig.get_path("include"), *include_paths(device_type="cuda")]
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "probe.cu"
        for threads in (320, 288, 384):
            probe.write_text(
                '#include "fitq_syav.cu"\n'
                f'using Layout = LayT2Fast<1664, 4480, {threads}>;\n'
                'static_assert(Layout::total <= 32768);\n'
                'static_assert(Layout::M_MAX == 2 * Layout::NW * 32);\n'
                'static_assert(Layout::P_CAP == 2048);\n'
            )
            cmd = ["nvcc", "-std=c++20", "-arch=sm_120", "--expt-relaxed-constexpr",
                   *[f"-I{p}" for p in includes], "-c", "probe.cu", "-o", "probe.o"]
            result = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
            if threads == 320:
                if result.returncode:
                    raise RuntimeError(result.stderr)
            elif not result.returncode or "t2 fast path requires ten warps" not in result.stderr:
                raise RuntimeError(f"missing width diagnostic for NT={threads}\n{result.stderr}")
            print(f"NT={threads} {'rejected' if result.returncode else 'compiled'}", flush=True)


if __name__ == "__main__":
    main()
