"""Relocatable, lazy CUDA builds; importing the package performs no compilation."""
import hashlib
import os
from pathlib import Path
from threading import RLock

_ROOT = Path(__file__).resolve().parent / "csrc"
_BUILD_LOCK = RLock()


def include_dir():
    return _ROOT / "include"


def _bundled_file(directory, name):
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError("Expected a bundled source basename")
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(f"Bundled kernel source is missing: {path}")
    return path


def header_path(name):
    return _bundled_file(include_dir(), name)


def source_path(name):
    return _bundled_file(_ROOT / "cuda", name)


def cutlass_include_paths():
    """Use an explicit source checkout; never download dependencies implicitly."""
    root = Path(os.environ.get("CUTLASS_PATH", "/opt/cutlass-src")).expanduser()
    includes = (root / "include", root / "tools/util/include")
    required = (includes[0] / "cutlass/cutlass.h",
                includes[0] / "cute/tensor.hpp",
                includes[1] / "cutlass/util/packed_stride.hpp")
    if not all(p.is_file() for p in required):
        raise RuntimeError(
            "CUTLASS headers are missing. Set CUTLASS_PATH to a CUTLASS v4.5.0 "
            "source checkout containing include/ and tools/util/include/. "
            "See docs/installation.md.")
    return [str(p.resolve()) for p in includes]


def load_cuda(name, filename, *, cutlass=False):
    """Compile for SM100a with a private cache name and restore caller settings."""
    import torch
    from torch.utils.cpp_extension import CUDA_HOME, load

    source = source_path(filename)
    if not torch.cuda.is_available():
        raise RuntimeError("Fidel NVFP4 CUDA operators require a local SM100 GPU")
    capability = torch.cuda.get_device_capability()
    if capability != (10, 0):
        raise RuntimeError(f"These kernels target SM100 (B200/GB200); found SM{capability[0]}{capability[1]}")
    if CUDA_HOME is None:
        raise RuntimeError("CUDA development toolkit and nvcc are required for JIT compilation")
    includes = [str(include_dir())]
    flags = ["-O3"]
    if cutlass:
        includes.extend(cutlass_include_paths())
        flags.append("--expt-relaxed-constexpr")
    hasher = hashlib.sha256()
    hasher.update(source.read_bytes())
    for hdr in sorted(include_dir().glob("*.cuh")):
        hasher.update(hdr.read_bytes())
    tag = hasher.hexdigest()[:10]
    with _BUILD_LOCK:
        previous = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "10.0a"
        try:
            return load(
                name=f"fidel_nvfp4_standalone_{name}_{tag}",
                sources=[str(source)],
                extra_include_paths=includes,
                extra_cuda_cflags=flags,
                verbose=os.environ.get("FIDEL_NVFP4_BUILD_VERBOSE") == "1",
            )
        finally:
            if previous is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = previous
