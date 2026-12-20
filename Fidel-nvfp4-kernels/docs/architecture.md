# NVFP4 architecture

## Packed representation

`Packed` stores a logical matrix `[M, K]` using three tensors:

| Field | Storage | Shape | Meaning |
| --- | --- | --- | --- |
| `data` | `torch.uint8` | `[M, K / 2]` | Two signed E2M1 codes per byte; low nibble first |
| `scales` | `torch.uint8` | `[M, K / 16]` | Raw positive finite E4M3FN scale codes |
| `global_scale` | `torch.float32` | Scalar or `[M]` | Tensor-wide or row-local scale |

E2M1 magnitudes are `0, 0.5, 1, 1.5, 2, 3, 4, 6`; the sign bit includes negative zero. E4M3FN decoding accepts finite nonnegative codes 0 through 126. The CPU reference rejects nonfinite and sign-bit scale encodings.

For group index `g = floor(k / 16)`:

```text
X[m,k] ≈ decode_e2m1(data[m,k]) × decode_e4m3(scales[m,g]) × global_scale[m]
```

The global scale may be shared across all rows. Group scales contribute 0.5 bits per value beyond the four-bit codes; this excludes FP32 global scales and tile padding.

## Forward path

```mermaid
flowchart LR
    X[Activation matrix] --> QX[Quantize groups of 16]
    W[Weight matrix] --> QW[Quantize groups of 16]
    QX --> PX[Packed E2M1 + E4M3 scales]
    QW --> PW[Packed E2M1 + E4M3 scales]
    PX --> G[CUTLASS SM100 block-scaled GEMM]
    PW --> G
    G --> S[Apply FP32 global scales]
    S --> Y[FP32 output and optional bias]
```

`quantize` selects a global scale from the maximum magnitude with `6 × 448 × (16/17)` headroom. Zero inputs clamp that scale to the smallest positive normal FP32 value. CUDA helpers implement deterministic ties-to-even rounding and the optional seeded EDEN path.

EDEN uses separate Philox streams for scale and value rounding. The exact correction, finite-scale selection, and sample addressing are retained in `nvfp4_math.cuh` and `nvfp4_group_quant.cuh`; stochastic behavior must be checked with native tests rather than inferred from CPU format tests.

## Block-scaled GEMM

For logical operands `A[M,K]` and `B[N,K]`, the result is `A @ B.T`:

```text
C[m,n] = GA[m] × GB[n] × Σg (SA[m,g] × SB[n,g] × Σk∈g QA[m,k] × QB[n,k])
```

The E4M3 scales stay inside the reduction over groups. Replacing them with row averages changes the operator.

The default CUTLASS collective uses FP32 accumulation/output, a `128 × 128 × 256` tile, and a `1 × 1 × 1` cluster. The wrapper pads M/N to 128 and K to 256, repacks scale tiles into the required blocked layout, then crops to the logical shape. A CUDA operand-layout kernel and a PyTorch layout implementation provide two ways to produce the same layout.

`gemm_scalar` is a CUDA comparison path. `reference.packed_gemm_reference` independently decodes the supplied packed bytes and accumulates group contributions with PyTorch FP32. It does not independently validate the CUDA quantizer that produced those bytes.

## Backward and saved operands

`linear` retains the quantized activation and weight operands. Backward uses shared random-sign Hadamard rotations along the paired reduction dimension, with independent quantization streams:

- Input gradient: rotate the upstream gradient and the transposed saved weight along the output dimension, then multiply.
- Weight gradient: transpose/rotate the upstream gradient and the saved activation along the batch dimension, then multiply.
- Bias gradient: sum the upstream gradient over rows.

RHT panels contain 128 elements. The packed-transpose implementation dequantizes, stages, rotates, and requantizes through shared memory/registers. TMA double buffering and the H8/H16 MMA primitives support this path. The native tests include partial tails and reuse of both TMA stages.

This is an approximate quantized training rule. Finite gradients and packed-operator parity do not establish equality to dense full-precision gradients.

## Causal projection mode

`set_causal_runtime(True)` selects row-local activation global scales and fixed 128-row projection tiles through `stable_native_linear`. `set_rounding_epoch` controls reproducible fresh rounding streams. This design prevents later rows from changing the activation maximum used by earlier rows. Experimental fused dispatches are rejected in causal mode.

Runtime dispatch settings are process-global; concurrent callers must coordinate changes to them.

## Compatibility bridge

`checkpoint_bridge_linear` preserves an older projection operator: deterministic E2M1 codes are unpacked to BF16, a BF16-rounded dot product is multiplied by row-mean group scales, and a local straight-through gradient surrogate is used. It is **not** the block-scaled GEMM above. `set_forward_blend` and `stable_native_linear` retain this optional compatibility behavior; the default blend is 1.0, using the recipe output.

## Source map

| Files | Responsibility |
| --- | --- |
| `nvfp4_math.cuh`, `nvfp4_group_quant.cuh` | Formats, Philox rounding, per-group quantization |
| `nvfp4_quant_gemm.cu` | Quantize/dequantize, scalar GEMM, RHT |
| `cutlass_nvfp4_gemm.cu`, `cutlass_operand_layout.cu` | Tensor-core GEMM and operand preparation |
| `fused_rht_eden.cu`, `tma_requant.cuh`, `h8_h16_mma.cuh` | Packed transpose, RHT, EDEN, TMA staging |
| `fused_forward_quant_gemm.cu`, `fused_backward_requant_gemm.cu` | Experimental CUDA fusion |
| `nvfp4_tile_producer.cuh`, `nvfp4_group_shared_producer.cuh`, `rht_requant_tile_producer.cuh` | Experimental tensor-core producers |
| `fp4_swizzled_smem.cuh`, `division_free_tile_raster.cuh` | Shared-memory addressing and tile scheduling |
| `backends/tensorcore_*.py` | Experimental TileLang TCGEN05 kernels |
| `checkpoint_nvfp4_bridge.cu` | Separate legacy projection quantizer |

`source_provenance.json` records the exact extraction hashes and adaptation boundaries. No full-model code, model weights, dataset, or hosted training orchestration is required by this package.
