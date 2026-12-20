"""Experimental shared-memory NVFP4 quantization plus TCGEN05 GEMM."""
from functools import lru_cache
from .._build import include_dir, header_path

import torch

from .tensorcore_packed_gemm import _enable_ue4m3_nvfp4_descriptor


def _producer_source():
    root = include_dir()
    math = (root / "nvfp4_math.cuh").read_text().replace("#pragma once", "")
    group = (root / "nvfp4_group_quant.cuh").read_text().replace(
        "#pragma once", "").replace('#include "nvfp4_math.cuh"', "")
    smem = (root / "fp4_swizzled_smem.cuh").read_text().replace("#pragma once", "")
    producer = (root / "nvfp4_group_shared_producer.cuh").read_text().replace(
        "#pragma once", "")
    return "\n".join((math, group, smem, producer))


@lru_cache(maxsize=16)
def _kernel(m: int, n: int, k: int, seed_x: int, seed_w: int):
    import tilelang
    import tilelang.language as T
    from tilelang.layout import make_half_bank_swizzled_layout

    _enable_ue4m3_nvfp4_descriptor()
    source = _producer_source()
    kp = (k + 63) // 64 * 64

    @tilelang.jit
    def make_kernel():
        @T.prim_func
        def main(
            X: T.Tensor((m, k), T.float32),
            W: T.Tensor((n, k), T.float32),
            GX: T.Tensor((1,), T.float32),
            GW: T.Tensor((1,), T.float32),
            QX: T.Tensor((m, k // 2), T.uint8),
            SX: T.Tensor((m, k // 16), T.uint8),
            QW: T.Tensor((n, k // 2), T.uint8),
            SW: T.Tensor((n, k // 16), T.uint8),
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
                sa_s = T.alloc_shared((128,), T.uint32)
                sb_s = T.alloc_shared((128,), T.uint32)
                sa_bytes = T.alloc_shared((128, 4), T.uint8)
                sb_bytes = T.alloc_shared((128, 4), T.uint8)
                acc = T.alloc_tmem((128, 128), T.float32)
                sa_t = T.alloc_tmem((128, 4), T.uint32)
                sb_t = T.alloc_tmem((128, 4), T.uint32)
                result = T.alloc_fragment((128, 128), T.float32)
                done = T.alloc_barrier([1])
                tx = T.get_thread_binding()
                T.use_swizzle(8)
                for ko in T.serial(kp // 64):
                    for wave in T.serial(4):
                        row = tx // 4 + wave * 32
                        group = tx % 4
                        T.call_extern(
                            "fidel_quantize_group_shared", T.access_ptr(X, "r"), m, k,
                            by * 128 + row, row, ko, group, GX[0], seed_x,
                            T.access_ptr(a_s, "w"), T.access_ptr(sa_bytes, "w"),
                            T.access_ptr(QX, "w"), T.access_ptr(SX, "w"),
                            T.cast(bx == 0, T.int32), dtype=T.int32,
                        )
                        T.call_extern(
                            "fidel_quantize_group_shared", T.access_ptr(W, "r"), n, k,
                            bx * 128 + row, row, ko, group, GW[0], seed_w,
                            T.access_ptr(b_s, "w"), T.access_ptr(sb_bytes, "w"),
                            T.access_ptr(QW, "w"), T.access_ptr(SW, "w"),
                            T.cast(by == 0, T.int32), dtype=T.int32,
                        )
                    T.sync_threads()
                    for r in T.Parallel(128):
                        sa_s[r] = (T.cast(sa_bytes[r, 0], T.uint32)
                                   | (T.cast(sa_bytes[r, 1], T.uint32) << 8)
                                   | (T.cast(sa_bytes[r, 2], T.uint32) << 16)
                                   | (T.cast(sa_bytes[r, 3], T.uint32) << 24))
                        sb_s[r] = (T.cast(sb_bytes[r, 0], T.uint32)
                                   | (T.cast(sb_bytes[r, 1], T.uint32) << 8)
                                   | (T.cast(sb_bytes[r, 2], T.uint32) << 16)
                                   | (T.cast(sb_bytes[r, 3], T.uint32) << 24))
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
                        C[row, col] = result[i, j] * GX[0] * GW[0]

        return main

    return make_kernel()


def fused_tensorcore_forward(x, w, *, seed_x=0, seed_w=1):
    """Return output and exact recipe packed stashes after two max reductions."""
    from ..runtime import Packed, _require_matrix

    _require_matrix(x)
    _require_matrix(w)
    if x.shape[1] != w.shape[1]:
        raise ValueError("linear input and weight reduction dimensions differ")
    if x.shape[1] % 64:
        raise ValueError("fused tensor-core forward requires a K multiple of 64")
    x = x.float().contiguous()
    w = w.float().contiguous()
    m, k = x.shape
    n = w.shape[0]
    gx = (x.abs().amax() / (6 * 448 * (16 / 17))).clamp_min(torch.finfo(torch.float32).tiny).reshape(1)
    gw = (w.abs().amax() / (6 * 448 * (16 / 17))).clamp_min(torch.finfo(torch.float32).tiny).reshape(1)
    qx = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    sx = torch.empty((m, k // 16), dtype=torch.uint8, device=x.device)
    qw = torch.empty((n, k // 2), dtype=torch.uint8, device=x.device)
    sw = torch.empty((n, k // 16), dtype=torch.uint8, device=x.device)
    y = torch.empty((m, n), dtype=torch.float32, device=x.device)
    _kernel(m, n, k, int(seed_x), int(seed_w))(x, w, gx, gw, qx, sx, qw, sw, y)
    return y, Packed(qx, sx, gx), Packed(qw, sw, gw)
