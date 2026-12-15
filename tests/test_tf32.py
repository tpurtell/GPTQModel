# SPDX-License-Identifier: Apache-2.0
"""The TF32 guards in every state of PyTorch's two TF32 settings. The environment variable acts when torch starts, so each
state gets a process of its own, with an environment of its own. No GPU needed: every guard acts before the first copy."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.utils import tf32


REPOSITORY = Path(__file__).resolve().parents[1]
STATE = """
import json, sys
import torch
from torch import nn
from gptqmodel.utils import glm5_core
from gptqmodel.utils.exl3_hessian import BoundedHessianAccumulator
from gptqmodel.utils.tf32 import cuda_matmul_uses_tf32
from gptqmodel.utils.v41_capture import V41Capture
from gptqmodel.utils.v41_routed_batch import V41RoutedBatch

matmul = torch.backends.cuda.matmul
exec(sys.argv[1])


class Reached(Exception):
    pass


def reached():
    raise Reached


class Accumulator(BoundedHessianAccumulator):      # its sum stays on the CPU
    device = torch.device("cuda")

    def _add_products(self, rows):
        reached()


def capture():                                     # so do this one's
    block = nn.Module()
    block.mlp = nn.Module()
    expert = lambda: nn.ModuleDict({name: nn.Linear(4, 4, bias=False) for name in ("gate_proj", "up_proj", "down_proj")})
    block.mlp.experts = nn.ModuleList([expert(), expert()])
    for item in block.mlp.experts:
        item.gate_proj, item.up_proj, item.down_proj = item["gate_proj"], item["up_proj"], item["down_proj"]
    made = V41Capture(block, [0], device="cpu", phase="gate_up")
    made.device = torch.device("cuda")
    return made


def refusal(call):
    try:
        call()
    except ValueError as error:
        return str(error)
    except Reached:
        pass
    return None


def quantize():
    real, torch.Tensor.to = torch.Tensor.to, lambda self, *args, **options: self.clone()
    try:
        glm5_core.quantize_projection(torch.randn(128, 128), {"H": torch.eye(128), "count": 128, "finalized": False},
                                      bits=4, device="cuda:0", codebook="mcg")
    finally:
        torch.Tensor.to = real


glm5_core._quantizer = reached
# Every token goes to expert 1 and only expert 0 is captured: nothing is copied to the device.
batch = V41RoutedBatch(hidden=torch.ones(2, 4), logits=torch.tensor([[0.1, 0.9]] * 2), weights=torch.ones(2, 1),
                       indices=torch.tensor([[1], [1]]))
try:
    matmul.allow_tf32
    readable = True
except RuntimeError:
    readable = False
print(json.dumps({"tf32": cuda_matmul_uses_tf32(), "readable": readable, "quantizer": refusal(quantize),
                  "hessian": refusal(lambda: Accumulator(4, device="cpu", kernel="torch").add(torch.ones(2, 4))),
                  "capture": refusal(lambda: capture().__enter__()),
                  "routed": refusal(lambda: capture().capture_routed(batch))}))
"""
# TORCH_ALLOW_TF32_CUBLAS_OVERRIDE, the setting made, whether a CUDA product then is TF32 (measured on an SM120 card: 2.9e-4
# against 2.1e-7 relative error) and whether ``allow_tf32`` can be read.
STATES = [
    (None, "pass", False, True),
    (None, "matmul.allow_tf32 = True", True, True),
    ("0", "pass", False, True),
    ("1", "pass", True, True),
    ("0", "matmul.fp32_precision = 'ieee'", False, True),
    ("1", "matmul.fp32_precision = 'ieee'", False, False),
    ("0", "matmul.fp32_precision = 'tf32'", True, False),
    ("1", "matmul.fp32_precision = 'tf32'", True, True),
    ("0", "torch.backends.fp32_precision = 'tf32'", True, False),
    ("1", "torch.backends.fp32_precision = 'tf32'", True, True),
    ("0", "torch.backends.fp32_precision = 'ieee'", False, True),
    ("1", "torch.backends.fp32_precision = 'ieee'", True, True),
    ("0", "matmul.fp32_precision = 'none'", False, True),
    ("1", "matmul.fp32_precision = 'none'", False, False),
    # The setting the messages name ends every state, the mixed ones too.
    ("1", "matmul.fp32_precision = 'ieee'; matmul.allow_tf32 = False", False, True),
    ("0", "matmul.fp32_precision = 'tf32'; matmul.allow_tf32 = False", False, True),
    ("0", "torch.backends.fp32_precision = 'tf32'; matmul.allow_tf32 = False", False, True),
]


@pytest.mark.skipif(not hasattr(torch.backends.cuda.matmul, "fp32_precision"), reason="PyTorch without fp32_precision")
@pytest.mark.parametrize("override,setting,uses_tf32,readable", STATES)
def test_the_guards_refuse_exactly_the_states_that_compute_tf32(tmp_path, override, setting, uses_tf32, readable):
    environment = {"PATH": os.defpath, "HOME": str(tmp_path), "PYTHONPATH": str(REPOSITORY)}
    if override is not None:
        environment["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = override
    done = subprocess.run([sys.executable, "-c", STATE, setting], env=environment, cwd=tmp_path, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    state = json.loads(done.stdout.splitlines()[-1])
    assert (state["tf32"], state["readable"]) == (uses_tf32, readable)
    for guard in ("quantizer", "capture", "routed"):
        assert (state[guard] is not None) is uses_tf32, guard
        assert not uses_tf32 or "torch.backends.cuda.matmul.allow_tf32 = False" in state[guard]
    # The Hessian products refuse the environment variable whatever the setting, and say so.
    if override == "1":
        assert "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 is set, whatever the PyTorch setting" in state["hessian"]
    else:
        assert (state["hessian"] is not None) is uses_tf32
        assert not uses_tf32 or "torch.backends.cuda.matmul.allow_tf32 = False" in state["hessian"]


@pytest.mark.parametrize("allowed", [False, True])
def test_older_pytorch_has_allow_tf32_alone(monkeypatch, allowed):
    monkeypatch.setattr(torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=allowed))
    assert tf32.cuda_matmul_uses_tf32() is allowed
