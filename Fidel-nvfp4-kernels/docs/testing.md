# Testing

## CPU tests

```bash
python -m pytest tests/cpu
```

Coverage includes:

- Every E2M1 nibble, signed zero, and all finite nonnegative E4M3 scale codes.
- Scalar and row-local global scales, zero padding, and extreme scale values.
- Group-scaled accumulation against a NumPy FP64 oracle; a negative case detects row-mean substitution.
- The separate legacy bridge's dtype-dependent epilogue rounding.
- Complete blocked-layout coordinates and padding for multiple matrix shapes.
- Fixed-row causal projection dispatch, seed behavior, prefix boundaries, and reference context restoration using synthetic CPU quantizers.
- Bundled header closure, optional-backend import behavior, and explicit compatibility-patch gating.

Synthetic CPU quantizers test dispatch and arithmetic contracts. They do not validate CUDA EDEN sampling, RHT implementation, native tensor cores, or GPU performance.

## SM100 tests

With the [native build prerequisites](installation.md) installed:

```bash
python -m pytest tests/gpu -m "gpu and not experimental" -s
```

Tests cover seeded quantization, quantization error bounds, CUTLASS/scalar/dequantized parity, same-byte reference comparisons, tail padding, row-local scales, RHT dot-product preservation, packed-transpose staging, TMA stage reuse, EDEN sample expectations, and finite/nonzero autograd gradients. Additional fused CUDA tests compare outputs and packed stashes with the staged path.

GPU tests skip when a local SM100 GPU is unavailable. On suitable hardware, missing compilers or headers cause a failure instead of silently falling back. The tests do not start containers or contact a compute provider.

Experimental TCGEN05 parity tests require the separate pinned TileLang setup and explicit opt-in described in [backends](backends.md).

## Distribution checks

```bash
python -m pip install build
python -m build
python -m pip install --no-deps dist/fidel_nvfp4_kernels-0.1.0-py3-none-any.whl
```

The wheel contains Python modules plus all seven CUDA translation units and nine headers. CUDA binaries are built at first use on the target machine; a pure-Python wheel tag does not imply that native operators run without a GPU/toolkit.

The publication process also tests an installed wheel outside this source tree, compares original CUDA/header hashes, checks retained runtime numerical ASTs, and scans the prepared repository for accidental project dependencies and credentials. The original training project is left unchanged.

## Interpretation

The standalone publication passes CPU and packaging checks and has a partial B200 test result. Two fused-forward parity cases completed before the bounded native run timed out during the remaining suite; the full native suite has not passed as a whole. See [validation results](validation.md). Passing packed GEMM parity is not evidence that a full model's accuracy or dense-gradient equivalence has been established.
