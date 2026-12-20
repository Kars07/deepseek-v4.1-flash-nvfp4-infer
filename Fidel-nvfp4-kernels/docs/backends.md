# Backends

| Path | Entry point | Purpose | Default? |
| --- | --- | --- | --- |
| CUTLASS SM100 | `gemm`, `linear` | Packed E2M1 × E4M3 block-scaled tensor-core arithmetic | Yes |
| Scalar CUDA | `runtime.gemm_scalar` | Native comparison implementation | No |
| PyTorch reference | `reference.packed_gemm_reference` | Independent packed-byte decoding and group-scaled accumulation | Tests/debugging |
| cuBLAS/PyTorch scaled MM | `runtime.gemm_cublas` | Diagnostic parity; requires PyTorch FP4 dtype support | No |
| CUDA fusion | `runtime.set_fused_dispatch(True)` | Experimental quantize/GEMM and backward fusion | No |
| TileLang TCGEN05 | `runtime.set_tensorcore_dispatch(True)` | Experimental shared-memory producers plus tensor-core consumer | No |
| Legacy compatibility bridge | `runtime.checkpoint_bridge_linear` | Preserve a different historical projection operator | No |

The scalar CUDA and PyTorch paths are comparison tools, not transparent CPU fallbacks for native operations. The experimental fused paths use tensor-wide global scales and do not support causal row-global dispatch.

## Experimental TileLang TCGEN05

The source implementation targets TileLang commit:

```text
fb5a47aed28f3b521f32c491b553220a5636e1b5
```

Its compatibility helper changes the FP4 instruction to:

```text
tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16
```

It also adjusts the E2M1/UE4M3 descriptor and K64 atom. **The helper edits a bundled TileLang CUDA header and patches TileLang code generation in the current process.** Use a dedicated virtual environment containing the pinned source build. The helper checks the expected FP4 delegate before editing and recognizes its own already-patched body on a later process invocation. It is not a general compatibility layer for other TileLang versions.

Nothing is changed by importing `fidel_nvfp4` or using its default CUTLASS operators. An explicit opt-in is required before an experimental TileLang operator can apply the compatibility patch:

```bash
export FIDEL_NVFP4_ALLOW_TILELANG_PATCH=1
python -m pytest tests/gpu -m experimental
```

Install the pinned TileLang source and its build dependencies separately; this repository does not install or patch them during package installation. Recreate that isolated environment to return to an unmodified TileLang installation.

## Performance claims

No new native benchmark was run for this standalone publication. Fusion names describe implementation structure; they do not promise a speedup for a particular shape or device. Compare matching packed operands, synchronize GPU timings, and report compilation separately when benchmarking.
