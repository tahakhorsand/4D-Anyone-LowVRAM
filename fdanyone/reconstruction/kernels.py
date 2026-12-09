import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch

@lru_cache(maxsize=1)
def extension():
    import importlib.util

    root = Path(__file__).parent / "cuda"
    build_dir = root / "build"
    prebuilt = build_dir / "fdanyone_4dgs_kernels.pyd"
    if os.name == "nt" and prebuilt.is_file():
        spec = importlib.util.spec_from_file_location("fdanyone_4dgs_kernels", prebuilt)
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    portable_cuda = Path(__file__).resolve().parents[2] / "python_runtime" / "cuda_12_8"
    scripts_dir = Path(__file__).resolve().parents[2] / "python_runtime" / "Scripts"
    if scripts_dir.is_dir():
        os.environ["PATH"] = f"{scripts_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    if portable_cuda.is_dir():
        os.environ["CUDA_HOME"] = str(portable_cuda)
        os.environ["CUDA_PATH"] = str(portable_cuda)
        os.environ["PATH"] = f"{portable_cuda / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    from torch.utils.cpp_extension import load

    build_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(b"".join(path.read_bytes() for path in sorted(root.glob("*.cu*")))).hexdigest()[:16]
    return load(
        name="fdanyone_4dgs_kernels",
        sources=[str(root / "extension.cu")],
        build_directory=str(build_dir),
        extra_cflags=["/O2"] if os.name == "nt" else ["-O2"],
        extra_cuda_cflags=["-O2", f"-DFDANYONE_KERNEL_SOURCE={digest}"],
    )

class Covariance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scale, left, right):
        inputs = tuple(t.contiguous() for t in (scale, left, right))
        ctx.save_for_backward(*inputs)
        return tuple(extension().covariance(*inputs))

    @staticmethod
    def backward(ctx, covariance, velocity, variance):
        gradients = [g.contiguous() for g in (covariance, velocity, variance)]
        return tuple(extension().covariance_backward(*ctx.saved_tensors, *gradients))
