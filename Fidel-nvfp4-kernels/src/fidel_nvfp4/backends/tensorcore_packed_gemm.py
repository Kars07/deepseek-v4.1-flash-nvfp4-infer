"""Experimental SM100 NVFP4 tensor-core consumer for fused producers.

This first checks the TCGEN05 scale layout against the validated CUTLASS
CollectiveBuilder. It does not yet fuse input quantization.
"""
from functools import lru_cache
from .._build import include_dir, header_path

import torch


def _enable_ue4m3_nvfp4_descriptor():
    from .sm100_nvfp4_codegen import enable_nvfp4_tcgen05
    enable_nvfp4_tcgen05()


@lru_cache(maxsize=16)
def _kernel(m: int, n: int, k: int):
    import tilelang
    import tilelang.language as T
    from tilelang.layout import make_half_bank_swizzled_layout

    _enable_ue4m3_nvfp4_descriptor()
    if m % 128 or n % 128 or k % 64:
        raise ValueError("experimental tensor-core kernel needs 128x128x64 padding")
    smem_source = (header_path("fp4_swizzled_smem.cuh")
                   .read_text().replace("#pragma once", ""))

    @tilelang.jit
    def make_kernel():
        @T.prim_func
        def main(
            A: T.Tensor((m, k // 2), T.uint8),
            B: T.Tensor((n, k // 2), T.uint8),
            SA: T.Tensor((m, k // 16), T.uint8),
            SB: T.Tensor((n, k // 16), T.uint8),
            C: T.Tensor((m, n), T.float32),
        ):
            with T.Kernel(n // 128, m // 128, threads=128) as (bx, by):
                T.import_source(smem_source)
                a_s = T.alloc_shared((128, 64), T.float4_e2m1_unpacked)
                b_s = T.alloc_shared((128, 64), T.float4_e2m1_unpacked)
                T.annotate_layout({
                    a_s: make_half_bank_swizzled_layout(a_s),
                    b_s: make_half_bank_swizzled_layout(b_s),
                })
                sa_s = T.alloc_shared((128,), T.uint32)
                sb_s = T.alloc_shared((128,), T.uint32)
                acc = T.alloc_tmem((128, 128), T.float32)
                sa_t = T.alloc_tmem((128, 4), T.uint32)
                sb_t = T.alloc_tmem((128, 4), T.uint32)
                result = T.alloc_fragment((128, 128), T.float32)
                done = T.alloc_barrier([1])
                tx = T.get_thread_binding()
                T.use_swizzle(8)

                for ko in T.serial(k // 64):
                    for r in T.Parallel(128):
                        T.call_extern(
                            "fidel_load_packed_k64", T.access_ptr(A, "r"), k,
                            by * 128 + r, ko, T.access_ptr(a_s, "w"), r,
                            dtype=T.int32)
                        T.call_extern(
                            "fidel_load_packed_k64", T.access_ptr(B, "r"), k,
                            bx * 128 + r, ko, T.access_ptr(b_s, "w"), r,
                            dtype=T.int32)
                        sa_s[r] = (T.cast(SA[by * 128 + r, ko * 4], T.uint32)
                                   | (T.cast(SA[by * 128 + r, ko * 4 + 1], T.uint32) << 8)
                                   | (T.cast(SA[by * 128 + r, ko * 4 + 2], T.uint32) << 16)
                                   | (T.cast(SA[by * 128 + r, ko * 4 + 3], T.uint32) << 24))
                        sb_s[r] = (T.cast(SB[bx * 128 + r, ko * 4], T.uint32)
                                   | (T.cast(SB[bx * 128 + r, ko * 4 + 1], T.uint32) << 8)
                                   | (T.cast(SB[bx * 128 + r, ko * 4 + 2], T.uint32) << 16)
                                   | (T.cast(SB[bx * 128 + r, ko * 4 + 3], T.uint32) << 24))
                    T.fence_proxy_async()
                    T.sync_threads()
                    if 64 <= tx < 96:
                        T.tcgen05_sf_warp_transpose(sa_s)
                        T.tcgen05_sf_warp_transpose(sb_s)
                        T.fence_proxy_async()
                    T.sync_threads()
                    if tx < 32:
                        T.tcgen05_cp_warpx4(sa_s, sa_t)
                        T.tcgen05_cp_warpx4(sb_s, sb_t)
                        T.tcgen05_gemm_blockscaled(
                            a_s, b_s, acc, sa_t, sb_t,
                            transpose_B=True, mbar=done[0],
                            clear_accum=ko == 0, k_start=ko * 64,
                            sf_a_granularity_k=16, sf_b_granularity_k=16,
                        )
                    T.mbarrier_wait_parity(done[0], ko & 1)
                    T.sync_threads()
                T.copy(acc, result)
                for i, j in T.Parallel(128, 128):
                    C[by * 128 + i, bx * 128 + j] = result[i, j]

        return main

    return make_kernel()


def gemm_packed_tensorcore(a, b):
    """Consume already quantized/padded Packed operands with TCGEN05."""
    from ..runtime import _pad_cutlass, Packed

    if a.shape[1] != b.shape[1]:
        raise ValueError("GEMM reduction dimensions differ")
    m, k = a.shape
    n = b.shape[0]
    ap, asp = _pad_cutlass(a, m, k)
    bp, bsp = _pad_cutlass(b, n, k)
    mp, kp, np = ap.shape[0], ap.shape[1] * 2, bp.shape[0]
    out = torch.empty((mp, np), device=ap.device, dtype=torch.float32)
    _kernel(mp, np, kp)(ap, bp, asp, bsp, out)
    return out[:m, :n] * (a.global_scale * b.global_scale)
