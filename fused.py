from functools import cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


@cache
def load_extension():
    root = Path(__file__).resolve().parent / "csrc"
    load(
        name="fused_rmsnorm_cuda",
        sources=[str(root / "register.cpp"), str(root / "kernel.cu")],
        extra_cuda_cflags=["-O3", "-lineinfo"],
        is_python_module=False,
        verbose=False,
    )


def fused(x, residual, weight, eps=1e-5):
    load_extension()
    return torch.ops.fused_rmsnorm.forward(x, residual, weight, eps)


def eager(x, residual, weight, eps=1e-5):
    added = x + residual
    fp32 = added.float()
    scale = torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + eps)
    return added, (fp32 * scale).to(added.dtype) * weight
