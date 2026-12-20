"""Experimental packed-transpose RHT/EDEN producer plus SM100 FP4 GEMM.

The global maximum prepass is retained so microscale selection uses exactly
the same global scalar as the separately materialized recipe path.
"""
from functools import lru_cache
from .._build import include_dir, header_path

import torch

from .tensorcore_packed_gemm import _enable_ue4m3_nvfp4_descriptor


def _producer_source():
    root = include_dir()
    math = (root / "nvfp4_math.cuh").read_text().replace("#pragma once", "")
    group = (root / "nvfp4_group_quant.cuh").read_text().replace(
        "#pragma once", "").replace('#include "nvfp4_math.cuh"', "")
    rht = (root / "h8_h16_mma.cuh").read_text().replace("#pragma once", "")
    producer = (root / "rht_requant_tile_producer.cuh").read_text().replace(
        "#pragma once", "").replace('#include "nvfp4_group_quant.cuh"', "")
    producer = producer.replace('#include "h8_h16_mma.cuh"', "")
    smem = (root / "fp4_swizzled_smem.cuh").read_text().replace("#pragma once", "")
    return "\n".join((math, group, rht, producer, smem))


@lru_cache(maxsize=16)
def _kernel(m: int, n: int, k: int, source_rows: int, source_cols: int,
            rotation_seed: int, rounding_seed: int):
    import tilelang
    import tilelang.language as T
    from tilelang.layout import make_half_bank_swizzled_layout

    _enable_ue4m3_nvfp4_descriptor()
    source = _producer_source()
    mp = (m + 127) // 128 * 128
    kp = (k + 255) // 256 * 256

    @tilelang.jit
    def make_kernel():
        @T.prim_func
        def main(
            A: T.Tensor((mp, kp // 2), T.uint8),
            SA: T.Tensor((mp, kp // 16), T.uint8),
            GA: T.Tensor((1,), T.float32),
            Source: T.Tensor((source_rows, source_cols // 2), T.uint8),
            SourceScales: T.Tensor((source_rows, source_cols // 16), T.uint8),
            SourceGlobal: T.Tensor((1,), T.float32),
            OutputGlobal: T.Tensor((1,), T.float32),
            C: T.Tensor((m, n), T.float32),
        ):
            with T.Kernel(T.ceildiv(n, 128), T.ceildiv(m, 128), threads=128) as (bx, by):
                T.import_source(source)
                a_s = T.alloc_shared((128, 64), T.float4_e2m1_unpacked)
                b_s = T.alloc_shared((128, 64), T.float4_e2m1_unpacked)
                T.annotate_layout({
                    a_s: make_half_bank_swizzled_layout(a_s),
                    b_s: make_half_bank_swizzled_layout(b_s),
                })
                b_codes = T.alloc_shared((128, 128), T.uint8)
                b_scale_bytes = T.alloc_shared((128, 8), T.uint8)
                b_words = T.alloc_shared((128, 2), T.uint32)
                rht_input = T.alloc_shared((4, 128), T.float32)
                rht_output = T.alloc_shared((4, 128), T.float32)
                sa_s = T.alloc_shared((128,), T.uint32)
                sb_s = T.alloc_shared((128,), T.uint32)
                acc = T.alloc_tmem((128, 128), T.float32)
                sa_t = T.alloc_tmem((128, 4), T.uint32)
                sb_t = T.alloc_tmem((128, 4), T.uint32)
                result = T.alloc_fragment((128, 128), T.float32)
                done = T.alloc_barrier([1])
                tx = T.get_thread_binding()
                T.use_swizzle(8)

                for panel in T.serial(kp // 128):
                    for rr in T.serial(32):
                        T.call_extern(
                            "fidel_requant_transpose_k128",
                            T.access_ptr(Source, "r"),
                            T.access_ptr(SourceScales, "r"),
                            T.access_ptr(SourceGlobal, "r"),
                            T.access_ptr(OutputGlobal, "r"),
                            source_rows, source_cols, k,
                            bx * 128 + (tx // 32) + 4 * rr, panel,
                            rotation_seed, rounding_seed,
                            T.access_ptr(rht_input, "w"),
                            T.access_ptr(rht_output, "w"),
                            T.access_ptr(b_codes, "w"),
                            T.access_ptr(b_scale_bytes, "w"),
                            T.access_ptr(b_words, "w"),
                            dtype=T.int32,
                        )
                    T.sync_threads()
                    for half in T.serial(2):
                        ko = panel * 2 + half
                        for r in T.Parallel(128):
                            T.call_extern(
                                "fidel_load_packed_k64", T.access_ptr(A, "r"), kp,
                                by * 128 + r, ko, T.access_ptr(a_s, "w"), r,
                                dtype=T.int32)
                            T.call_extern(
                                "fidel_stage_unpacked_k64", T.access_ptr(b_codes, "r"),
                                128, half * 64, T.access_ptr(b_s, "w"), r,
                                dtype=T.int32)
                            sa_s[r] = (T.cast(SA[by * 128 + r, ko * 4], T.uint32)
                                       | (T.cast(SA[by * 128 + r, ko * 4 + 1], T.uint32) << 8)
                                       | (T.cast(SA[by * 128 + r, ko * 4 + 2], T.uint32) << 16)
                                       | (T.cast(SA[by * 128 + r, ko * 4 + 3], T.uint32) << 24))
                            sb_s[r] = b_words[r, half]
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
                    row = by * 128 + i
                    col = bx * 128 + j
                    if row < m and col < n:
                        C[row, col] = result[i, j] * GA[0] * OutputGlobal[0]

        return main

    return make_kernel()


def fused_tensorcore_backward_requant(gradient, saved, *, rotation_seed=0,
                                     rounding_seed=1):
    """One GEMM CTA family fuses saved-operand RHT, EDEN, and TCGEN05."""
    from ..runtime import _fused_ext, _pad_cutlass

    m, k = gradient.shape
    source_rows, source_cols = saved.shape
    if source_cols % 128:
        raise ValueError("RHT requantization requires a source width multiple of 128")
    if k != (source_rows + 127) // 128 * 128:
        raise ValueError("gradient reduction does not match saved rows")
    global_scale = _fused_ext().packed_transpose_global(
        saved.data, saved.scales, saved.global_scale, int(rotation_seed))
    ap, asp = _pad_cutlass(gradient, m, k)
    y = torch.empty((m, source_cols), dtype=torch.float32, device=ap.device)
    _kernel(m, source_cols, k, source_rows, source_cols,
            int(rotation_seed), int(rounding_seed))(
                ap, asp, gradient.global_scale.reshape(1),
                saved.data, saved.scales, saved.global_scale.reshape(1),
                global_scale.reshape(1), y)
    return y
