"""JIT compiler and loader for HERA's CUDA C++ extension."""

from __future__ import annotations

import os
import time
import torch
from torch.utils.cpp_extension import load

_HERA_EXT = None


def load_hera_cuda(verbose: bool = False):
    """Compiles (if not cached) and returns the HERA CUDA C++ extension module."""
    global _HERA_EXT
    if _HERA_EXT is not None:
        return _HERA_EXT

    if not torch.cuda.is_available():
        raise RuntimeError("HERA requires an NVIDIA CUDA-capable GPU, but torch.cuda.is_available() is False.")

    if os.name != "nt" and os.path.isdir("/usr/local/cuda/bin"):
        cur_path = os.environ.get("PATH", "")
        if "/usr/local/cuda/bin" not in cur_path:
            os.environ["PATH"] = f"/usr/local/cuda/bin:{cur_path}"

    cu_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "hera_kernels.cu")
    build_dir = os.environ.get("HERA_CUDA_BUILD_DIR", None)
    if build_dir:
        os.makedirs(build_dir, exist_ok=True)

    cuda_cflags = ["-O3", "--use_fast_math"]
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability()
        cuda_cflags.append(f"-arch=sm_{major}{minor}")

    t0 = time.perf_counter()
    _HERA_EXT = load(
        name="hera_cuda_ext",
        sources=[cu_path],
        build_directory=build_dir,
        extra_cuda_cflags=cuda_cflags,
        verbose=verbose,
    )
    if verbose:
        print(f"[HERA] Loaded hera_cuda_ext in {time.perf_counter() - t0:.2f}s")
    return _HERA_EXT
