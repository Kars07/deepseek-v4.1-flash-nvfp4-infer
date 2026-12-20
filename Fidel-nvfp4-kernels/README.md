# Fidel-nvfp4-kernels

Standalone NVFP4 kernels from **4E-AI**, built for NVIDIA Blackwell SM100 GPUs.

The library brings together packed FP4 quantization, block-scaled matrix multiplication, randomized Hadamard transforms, and PyTorch autograd. CUDA sources, Python operators, reference implementations, and tests are arranged in one installable package.

## What is included

- **NVFP4 storage:** two E2M1 values per byte, an E4M3 scale for each group of 16 values, and FP32 global scales.
- **Quantization:** deterministic rounding and stochastic EDEN quantization with seeded Philox streams.
- **Matrix multiplication:** a CUTLASS SM100 block-scaled GEMM, with scalar CUDA and PyTorch reference paths for comparison.
- **Backward kernels:** packed transpose, randomized Hadamard rotation, and requantization for input and weight gradients.
- **PyTorch integration:** functional operators, `RecipeLinear`, and optional helpers for replacing linear layers.
- **Experimental backends:** fused CUDA producers and TileLang TCGEN05 implementations.

The default matrix multiplication applies each group scale **inside the reduction**. The separate legacy compatibility bridge uses different arithmetic and is documented explicitly.

## Repository layout

```text
src/fidel_nvfp4/
  runtime.py                 Packed tensors, quantization, GEMM, autograd
  reference.py               Independent FP4 decoding and GEMM references
  _build.py                  Lazy builds and relocatable source lookup
  csrc/cuda/                 CUDA operators and CUTLASS integration
  csrc/include/              Quantization, RHT, TMA, and tile primitives
  backends/                  Experimental TileLang TCGEN05 backends
tests/
  cpu/                       Format, arithmetic, layout, and packaging tests
  gpu/                       Native parity, gradients, and fused paths
docs/                        Architecture, installation, backends, testing
examples/                    Minimal local operator example
```

## Installation

CPU reference tests require Python, PyTorch, NumPy, and pytest:

```bash
git clone https://github.com/4E-AI/Fidel-nvfp4-kernels.git
cd Fidel-nvfp4-kernels
python -m pip install -e ".[test]"
python -m pytest tests/cpu
```

Native kernels require an **SM100 GPU such as B200/GB200**, a compatible CUDA development toolkit and PyTorch build, a C++ compiler, Ninja, and **CUTLASS v4.5.0**. Set `CUTLASS_PATH` to the CUTLASS source checkout. Compilation happens on the first CUDA operator call; importing the library does not compile extensions.

See [installation](docs/installation.md) for the native setup and [testing](docs/testing.md) for GPU commands.

## Minimal operator example

```python
import torch
from fidel_nvfp4 import gemm, quantize

x = torch.randn(128, 256, device="cuda")
w = torch.randn(128, 256, device="cuda")

a = quantize(x, eden=True, seed=71)
b = quantize(w, eden=True, seed=73)
y = gemm(a, b)  # [128, 128], FP32 output
```

`gemm(a, b)` computes `a @ b.T`. Quantized matrix widths must be divisible by 16; the CUTLASS wrapper pads tiles internally. The RHT path uses groups of 128.

## Documentation

- [Architecture and numerical contracts](docs/architecture.md)
- [Installation and build requirements](docs/installation.md)
- [Backend differences and experimental features](docs/backends.md)
- [Tests and verification limits](docs/testing.md)

Publication checks pass **57 CPU tests**, including testing an installed wheel outside the checkout. A bounded **B200** run completed the two fused-forward parity cases before the remaining suite reached its time limit. Full native verification is **incomplete**; see [validation results](docs/validation.md). No new throughput improvement is claimed.

## License

[Apache 2.0](LICENSE). External dependencies retain their own licenses; see [NOTICE](NOTICE).
