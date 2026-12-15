# SPDX-License-Identifier: Apache-2.0
"""Whether CUDA matmuls compute TF32 products. Quantization and Hessian products need IEEE FP32."""
import torch


TF32_OFF = "turn TF32 off with torch.backends.cuda.matmul.allow_tf32 = False"


def cuda_matmul_uses_tf32() -> bool:
    """``matmul.fp32_precision`` where PyTorch has it: it names what a product computes in every state, while reading
    ``allow_tf32`` raises once the two settings were mixed. Older PyTorch has ``allow_tf32`` alone."""
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        return matmul.fp32_precision == "tf32"
    return matmul.allow_tf32
