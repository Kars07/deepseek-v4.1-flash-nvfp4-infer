# Standalone publication validation

## Completed checks

| Check | Result |
| --- | --- |
| CPU reference, layout, import, and packaging tests | 57 passed |
| Same CPU tests against a wheel installed outside the checkout | 57 passed |
| Source distribution and wheel build | Completed using the setuptools PEP 517 backend |
| Bundled CUDA translation units and headers | All 7 translation units and 9 headers included |
| Original CUDA/header contents | Byte-identical to the extracted source files |
| Runtime numerical functions/classes | 38 ASTs retained, allowing only relocated backend imports |

The local CPU environment used Python 3.11, PyTorch 2.7.0, and NumPy 1.26.4. These checks do not execute native kernels.

## Bounded B200 run

A local test-runner dependency issue stopped an initial B200 invocation before any kernel test ran. The corrected standalone wheel was then tested on one B200 with 8 CPU cores and 32 GiB RAM. The invocation had a 240-second function timeout and a 210-second subprocess timeout, including JIT compilation.

The corrected run produced 59 successful test progress markers: the 57 CPU cases followed by the two fused-forward cases in the recorded collection order. Those native cases cover:

- Activation shape `[16, 256]`, weight shape `[32, 256]`.
- Activation shape `[129, 256]`, weight shape `[137, 256]`.
- Seeded packed-code, micro-scale, and global-scale equality against the staged quantizer.
- Fused-forward output parity with the default CUTLASS GEMM at `rtol=3e-4`, `atol=3e-4`.

The subprocess reached its time limit during the remaining suite and was terminated. A complete JUnit report was not written. The successful native cases above are identified from the saved progress stream and fixed test order; they are not a claim that the full native suite passed.

Remaining projection, RHT, backward, and experimental TCGEN05 checks are **not fully verified by this publication run**. The suite remains available under `tests/gpu/` for execution with a larger time allowance on suitable hardware. No additional paid run was started after the bounded test.

## What this establishes

The package imports and installs independently, preserves the extracted CUDA code, passes its CPU contracts, and has partial native forward-parity evidence. This is not a performance benchmark, a new BF16/NVFP4 comparison, a full-model accuracy result, or a complete native validation certificate.
