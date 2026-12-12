# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""Compile the SyAv t2 layout without loading the extension or requiring a GPU."""
from pathlib import Path
import shutil
import subprocess
import sysconfig

import pytest


@pytest.fixture(scope="module")
def t2_compiler():
    torch = pytest.importorskip("torch")

    if torch.version.cuda is None:
        pytest.skip("requires CUDA PyTorch headers")
    from torch.utils.cpp_extension import CUDA_HOME, include_paths

    nvcc = CUDA_HOME and shutil.which("nvcc", path=str(Path(CUDA_HOME) / "bin"))
    if not nvcc:
        pytest.skip("requires nvcc")
    targets = subprocess.run([nvcc, "--list-gpu-code"], check=True, capture_output=True, text=True)
    if "sm_120" not in targets.stdout.split():
        pytest.skip("requires nvcc with sm_120 support")
    source = Path(__file__).resolve().parents[1] / "gptqmodel_ext/exllamav3/quant"
    includes = [source, sysconfig.get_path("include"), *include_paths(device_type="cuda")]
    return [nvcc, "-std=c++20", "-arch=sm_120", "--expt-relaxed-constexpr",
            *[f"-I{p}" for p in includes]]


@pytest.mark.parametrize("threads", [320, 288, 384])
def test_t2_layout_width(t2_compiler, tmp_path, threads):
    (tmp_path / "probe.cu").write_text(
        '#include "fitq_syav.cu"\n'
        f'using Layout = LayT2Fast<1664, 4480, {threads}>;\n'
        'static_assert(Layout::total <= 32768);\n'
        'static_assert(Layout::M_MAX == 2 * Layout::NW * 32);\n'
        'static_assert(Layout::P_CAP == 2048);\n'
    )
    cmd = [*t2_compiler, "-c", "probe.cu", "-o", "probe.o"]
    result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    if threads == 320:
        assert result.returncode == 0, result.stderr
        assert (tmp_path / "probe.o").stat().st_size > 0
    else:
        assert result.returncode != 0
        assert "t2 fast path requires ten warps" in result.stderr, result.stderr
