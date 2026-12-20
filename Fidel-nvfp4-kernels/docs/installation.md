# Installation

## Python and CPU references

Use Python 3.10 or newer and a suitable PyTorch installation. CPU-only checks do not need CUDA, CUTLASS, TileLang, or access to the original Fidel repository.

```bash
python -m pip install -e ".[test]"
python -m pytest tests/cpu
```

The package declares `torch>=2.7` for the Python API and reference tools. That lower bound does not guarantee native compiler compatibility for every PyTorch/CUDA combination.

## Native SM100 kernels

The native target is SM100/SM100a, including B200 and GB200. Other Blackwell compute capabilities are not covered by these CUTLASS kernels. The build helper rejects a different capability before compilation.

Required components:

- A Linux development environment with an SM100 GPU.
- A CUDA development toolkit with `nvcc` and SM100a support. The source project's CUDA 13.2.1 development environment is the reference setup, including `<cuda/ptx>` TMA APIs.
- A PyTorch CUDA build compatible with the toolkit and driver. A CPU-only wheel cannot run native operators.
- A supported C++ compiler and Ninja.
- The CUTLASS v4.5.0 source checkout, including `include/` and `tools/util/include/`.

```bash
git clone --depth 1 --branch v4.5.0 https://github.com/NVIDIA/cutlass.git /path/to/cutlass
export CUTLASS_PATH=/path/to/cutlass
python -m pip install -e ".[test,cuda]"
python examples/quantized_linear.py
```

If `CUTLASS_PATH` is unset, `/opt/cutlass-src` is checked. An explicitly supplied but incomplete checkout is an error. The library does not clone or download dependencies automatically.

## Build behavior

CUDA compilation is lazy and uses PyTorch's extension cache. Each standalone extension has its own `fidel_nvfp4_standalone_*` name. CUDA and header sources are included in both source distributions and wheels, so compilation does not depend on the checkout's location.

During a build, the helper sets `TORCH_CUDA_ARCH_LIST=10.0a` and restores the previous value even if compilation fails. It does not enable fast math. `CUTLASS_PATH`, `MAX_JOBS`, and `TORCH_EXTENSIONS_DIR` can be set by the caller. Set `FIDEL_NVFP4_BUILD_VERBOSE=1` for compiler output.

An import alone does not compile CUDA, contact a service, patch TileLang, or allocate a remote GPU.

## Optional TileLang backend

TileLang is not a dependency of the default CUTLASS path. Use a separate environment and read [the compatibility patch details](backends.md#experimental-tilelang-tcgen05) before enabling it. Generic TileLang releases are not claimed compatible.
