"""NVFP4-Q x NVFP4-K MLA attention kernels & ablations for DeepSeek-V4.1-Flash.

DeepSeek-V4.1-Flash MLA dimensions (from nvidia/DeepSeek-V4.1-Flash-NVFP4/config.json):
  - num_attention_heads = 64
  - num_key_value_heads = 1 (shared compressed latent c_KV)
  - head_dim (nope / latent) = 512  (exact 4x128 RHT panels, 2x256 CUTLASS K-tiles)
  - qk_rope_head_dim = 64           (exact 4x16 NVFP4 groups)

Because c_KV is shared across all 64 query heads, absorbed MLA computes:
    scores = (Q_nope @ c_KV^T + Q_rope @ k_rope^T) * scale
where Q_nope has shape [B * S_q * H, 512] and c_KV has shape [S_kv, 512].
Shrinking Q to NVFP4 turns Q_nope @ c_KV^T into an SM100 FP4xFP4 Tensor Core GEMM!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F

from .runtime import (
    Packed,
    PreparedPacked,
    _cutlass_evt_ext,
    _ext,
    _flashmla_ext,
    gemm_both_prepared,
    gemm_prepared,
    prepare_cutlass_operand,
    quantize,
    quantize_fast_prepared,
    rht,
    rht_quantize_fast_prepared,
)


@dataclass(frozen=True)
class NVFP4MLAKVCache:
    """Compressed NVFP4 MLA KV cache storing c_KV (512-dim) and k_rope (64-dim)."""
    c_kv_packed: Packed
    c_kv_prepared: PreparedPacked
    k_rope_bf16: torch.Tensor
    k_rope_packed: Packed | None
    k_rope_prepared: PreparedPacked | None
    rht_seed: int | None = None

    @property
    def seq_len(self) -> int:
        return self.c_kv_packed.shape[0]

    def memory_bytes(self, *, quantize_rope: bool = False) -> int:
        total = (
            self.c_kv_packed.data.numel() * self.c_kv_packed.data.element_size()
            + self.c_kv_packed.scales.numel() * self.c_kv_packed.scales.element_size()
            + self.c_kv_packed.global_scale.numel() * self.c_kv_packed.global_scale.element_size()
        )
        if quantize_rope and self.k_rope_packed is not None:
            total += (
                self.k_rope_packed.data.numel() * self.k_rope_packed.data.element_size()
                + self.k_rope_packed.scales.numel() * self.k_rope_packed.scales.element_size()
                + self.k_rope_packed.global_scale.numel() * self.k_rope_packed.global_scale.element_size()
            )
        else:
            total += self.k_rope_bf16.numel() * self.k_rope_bf16.element_size()
        return total


def build_nvfp4_mla_kv_cache(
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    *,
    use_rht: bool = False,
    rht_seed: int = 1337,
    quantize_rope: bool = False,
    rowwise: bool = True,
) -> NVFP4MLAKVCache:
    """Pack compressed MLA KV latent c_KV [S_kv, 512] (+ optional k_rope [S_kv, 64]) into NVFP4."""
    c_src = rht(c_kv, rht_seed) if use_rht else c_kv
    c_packed = quantize(c_src, eden=False, seed=0, rowwise=rowwise)
    bp, sb = prepare_cutlass_operand(c_packed)
    c_prepared = PreparedPacked(
        data=bp,
        blocked_scales=sb,
        global_scale=c_packed.global_scale,
        logical_shape=c_packed.shape,
        padded_shape=(bp.shape[0], bp.shape[1] * 2),
    )

    k_rope_packed = None
    k_rope_prepared = None
    if quantize_rope:
        k_rope_packed = quantize(k_rope, eden=False, seed=0, rowwise=rowwise)
        rp, rsb = prepare_cutlass_operand(k_rope_packed)
        k_rope_prepared = PreparedPacked(
            data=rp,
            blocked_scales=rsb,
            global_scale=k_rope_packed.global_scale,
            logical_shape=k_rope_packed.shape,
            padded_shape=(rp.shape[0], rp.shape[1] * 2),
        )

    return NVFP4MLAKVCache(
        c_kv_packed=c_packed,
        c_kv_prepared=c_prepared,
        k_rope_bf16=k_rope.contiguous(),
        k_rope_packed=k_rope_packed,
        k_rope_prepared=k_rope_prepared,
        rht_seed=rht_seed if use_rht else None,
    )


def mla_scores_bf16(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Reference BF16 MLA attention logits: [M_q, S_kv]."""
    d_total = q_nope.shape[-1] + q_rope.shape[-1]
    scale = (1.0 / math.sqrt(d_total)) if scale is None else scale
    logits = (q_nope @ c_kv.T) + (q_rope @ k_rope.T)
    return logits * scale


def mla_scores_nvfp4_kv_only(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: NVFP4MLAKVCache,
    scale: float | None = None,
) -> torch.Tensor:
    """BF16 Q x dequantized NVFP4 K (mirrors standard NVFP4 KV cache serving)."""
    d_total = q_nope.shape[-1] + q_rope.shape[-1]
    scale = (1.0 / math.sqrt(d_total)) if scale is None else scale
    c_deq = kv_cache.c_kv_packed.dequantize(dtype=q_nope.dtype)
    q_src = rht(q_nope, kv_cache.rht_seed) if kv_cache.rht_seed is not None else q_nope
    logits = (q_src @ c_deq.T) + (q_rope @ kv_cache.k_rope_bf16.T)
    return logits * scale


def mla_scores_nvfp4_qk(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: NVFP4MLAKVCache,
    *,
    quantize_rope: bool = False,
    rowwise_q: bool = True,
    scale: float | None = None,
) -> torch.Tensor:
    """Shrunk NVFP4 Q x NVFP4 K MLA logits on Blackwell SM100 FP4 Tensor Cores.

    Uses single-launch fused RHT-128 + SM100 PTX e2m1x2 quantize + blocked-scale layout
    for Q_nope, SM100 CUTLASS NVFP4 BF16-epilogue GEMM, and a single-pass 128-bit
    vectorized CUDA epilogue fusing global scales + RoPE logits + 1/sqrt(d).
    """
    d_total = q_nope.shape[-1] + q_rope.shape[-1]
    scale = (1.0 / math.sqrt(d_total)) if scale is None else scale

    if rowwise_q and q_nope.dtype == torch.bfloat16:
        if kv_cache.rht_seed is not None:
            q_prep = rht_quantize_fast_prepared(q_nope, kv_cache.rht_seed)
        else:
            _, q_prep = quantize_fast_prepared(q_nope, want_scales=False)
        logits = gemm_both_prepared(q_prep, kv_cache.c_kv_prepared, out_dtype=torch.bfloat16, apply_scales=False)
        ga = q_prep.global_scale
    else:
        q_src = rht(q_nope, kv_cache.rht_seed) if kv_cache.rht_seed is not None else q_nope
        q_packed = quantize(q_src, eden=False, seed=0, rowwise=rowwise_q)
        logits = gemm_prepared(q_packed, kv_cache.c_kv_prepared, out_dtype=torch.bfloat16)
        ga = None

    if quantize_rope and kv_cache.k_rope_prepared is not None:
        qr_packed = quantize(q_rope, eden=False, seed=0, rowwise=rowwise_q)
        rope_logits = gemm_prepared(qr_packed, kv_cache.k_rope_prepared, out_dtype=torch.bfloat16)
    else:
        rope_logits = q_rope @ kv_cache.k_rope_bf16.T

    if ga is not None and logits.is_contiguous() and rope_logits.is_contiguous() and (logits.shape[1] % 8 == 0):
        return _ext().mla_fuse_scale_rope_bf16(
            logits,
            rope_logits,
            ga.contiguous(),
            kv_cache.c_kv_prepared.global_scale.contiguous(),
            float(scale),
        )

    logits.add_(rope_logits)
    logits.mul_(scale)
    return logits


def mla_scores_nvfp4_qk_evt(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: NVFP4MLAKVCache,
    *,
    scale: float | None = None,
) -> torch.Tensor:
    """Shrunk NVFP4 Q x NVFP4 K MLA logits using CUTLASS SM100 EVT fused epilogue.

    Fuses (ga[m] * inv_sqrt_d) * gb[n] * acc[m, n] + inv_sqrt_d * rope[m, n] directly
    inside the CUTLASS SM100 epilogue (eliminating the post-GEMM HBM round-trip!).
    """
    d_total = q_nope.shape[-1] + q_rope.shape[-1]
    scale = (1.0 / math.sqrt(d_total)) if scale is None else scale

    if kv_cache.rht_seed is not None:
        q_prep = rht_quantize_fast_prepared(q_nope, kv_cache.rht_seed)
    else:
        _, q_prep = quantize_fast_prepared(q_nope, want_scales=False)

    rope_logits = (q_rope @ kv_cache.k_rope_bf16.T).contiguous()
    mp, kp = q_prep.padded_shape
    np = kv_cache.c_kv_prepared.padded_shape[0]
    ga_scaled = (q_prep.global_scale * float(scale)).contiguous()
    gb_col = kv_cache.c_kv_prepared.global_scale.contiguous()

    return _cutlass_evt_ext().run_bf16_mla_evt(
        q_prep.data,
        q_prep.blocked_scales,
        kv_cache.c_kv_prepared.data,
        kv_cache.c_kv_prepared.blocked_scales,
        rope_logits,
        ga_scaled,
        gb_col,
        float(scale),
        mp,
        np,
        kp,
    )[: q_prep.logical_shape[0], : kv_cache.c_kv_prepared.logical_shape[0]]


@dataclass(frozen=True)
class TiledNVFP4MLAKVCache:
    """Chunked NVFP4 MLA KV cache (KV_TILE chunks) for L2-resident FlashMLA fusion."""
    tile_size: int
    c_kv_tiles: list[NVFP4MLAKVCache]
    rht_seed: int | None = None

    @property
    def seq_len(self) -> int:
        return sum(t.seq_len for t in self.c_kv_tiles)

    def memory_bytes(self) -> int:
        return sum(t.memory_bytes(quantize_rope=False) for t in self.c_kv_tiles)


def build_tiled_nvfp4_mla_kv_cache(
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    *,
    tile_size: int = 2048,
    use_rht: bool = True,
    rht_seed: int = 1337,
) -> TiledNVFP4MLAKVCache:
    s_kv = c_kv.shape[0]
    tiles = []
    for start in range(0, s_kv, tile_size):
        stop = min(start + tile_size, s_kv)
        tiles.append(
            build_nvfp4_mla_kv_cache(
                c_kv[start:stop].contiguous(),
                k_rope[start:stop].contiguous(),
                use_rht=use_rht,
                rht_seed=rht_seed,
                quantize_rope=False,
                rowwise=True,
            )
        )
    return TiledNVFP4MLAKVCache(tile_size=tile_size, c_kv_tiles=tiles, rht_seed=rht_seed if use_rht else None)


def mla_full_bf16(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    c_kv: torch.Tensor,
    k_rope: torch.Tensor,
    scale: float | None = None,
) -> torch.Tensor:
    """Reference end-to-end BF16 MLA attention output: O = softmax(scores) @ c_KV."""
    scores = mla_scores_bf16(q_nope, q_rope, c_kv, k_rope, scale=scale)
    probs = F.softmax(scores.float(), dim=-1).to(c_kv.dtype)
    return probs @ c_kv


def mla_full_nvfp4_evt_unfused(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: NVFP4MLAKVCache,
    scale: float | None = None,
) -> torch.Tensor:
    """End-to-end MLA using CUTLASS SM100 EVT logits + standard softmax + P @ deq(c_KV)."""
    scores = mla_scores_nvfp4_qk_evt(q_nope, q_rope, kv_cache, scale=scale)
    probs = F.softmax(scores.float(), dim=-1).to(torch.bfloat16)
    v_deq = kv_cache.c_kv_packed.dequantize(dtype=torch.bfloat16)
    out = probs @ v_deq
    if kv_cache.rht_seed is not None:
        out = _ext().irht_bf16(out.contiguous(), int(kv_cache.rht_seed))
    return out


def flashmla_l2_tiled_nvfp4_qk(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    tiled_kv: TiledNVFP4MLAKVCache,
    *,
    use_evt: bool = True,
    scale: float | None = None,
) -> torch.Tensor:
    """Full L2-Tiled SM100 FlashMLA: never materializes [M_q, S_kv] in HBM!

    1) Quantizes Q_nope ONCE via fused RHT-128 + SM100 PTX e2m1x2 + blocked scales.
    2) Loops over KV_TILE chunks (kept L2-hot on B200's 126 MB L2):
       - CUTLASS SM100 EVT computes L2-resident S_j = (Q_nope @ c_KV_j^T * ga * gb + rope_j) * scale
       - Fused online_softmax_rescale_bf16 updates (m, l), converts S_j -> P_j in-place, rescales O
       - Dequantizes tiny c_KV_j tile (2 MB in L2) and accumulates O += P_j @ c_KV_j
    3) Normalizes O / l and applies exact inverse RHT (H @ D) on tiny [M_q, 512] output.
    """
    m_q, d_v = q_nope.shape
    d_total = d_v + q_rope.shape[-1]
    scale = (1.0 / math.sqrt(d_total)) if scale is None else scale

    if tiled_kv.rht_seed is not None:
        q_prep = rht_quantize_fast_prepared(q_nope, tiled_kv.rht_seed)
    else:
        _, q_prep = quantize_fast_prepared(q_nope, want_scales=False)

    mp, kp = q_prep.padded_shape
    ga_scaled = (q_prep.global_scale * float(scale)).contiguous()

    running_m = torch.empty((m_q,), device=q_nope.device, dtype=torch.float32)
    running_l = torch.empty((m_q,), device=q_nope.device, dtype=torch.float32)
    out_acc = torch.zeros((m_q, d_v), device=q_nope.device, dtype=torch.float32)

    flashmla = _flashmla_ext()
    evt = _cutlass_evt_ext() if use_evt else None

    for idx, tile in enumerate(tiled_kv.c_kv_tiles):
        rope_tile = (q_rope @ tile.k_rope_bf16.T).contiguous()
        np = tile.c_kv_prepared.padded_shape[0]
        if use_evt:
            scores_j = evt.run_bf16_mla_evt(
                q_prep.data,
                q_prep.blocked_scales,
                tile.c_kv_prepared.data,
                tile.c_kv_prepared.blocked_scales,
                rope_tile,
                ga_scaled,
                tile.c_kv_prepared.global_scale.contiguous(),
                float(scale),
                mp,
                np,
                kp,
            )[:m_q, : tile.seq_len].contiguous()
        else:
            raw = gemm_both_prepared(q_prep, tile.c_kv_prepared, out_dtype=torch.bfloat16, apply_scales=False)
            scores_j = _ext().mla_fuse_scale_rope_bf16(
                raw, rope_tile, q_prep.global_scale.contiguous(),
                tile.c_kv_prepared.global_scale.contiguous(), float(scale)
            )

        # Overwrites scores_j in-place with P_j and rescales out_acc *= alpha in ONE kernel!
        flashmla.online_softmax_rescale_bf16(scores_j, running_m, running_l, out_acc, idx == 0)
        v_j = tile.c_kv_packed.dequantize(dtype=torch.bfloat16)
        out_acc.add_(torch.mm(scores_j, v_j))

    out = flashmla.finalize_normalize_bf16(out_acc, running_l)
    if tiled_kv.rht_seed is not None:
        out = _ext().irht_bf16(out.contiguous(), int(tiled_kv.rht_seed))
    return out


def attention_output_metrics(ref_out: torch.Tensor, test_out: torch.Tensor) -> Dict[str, float]:
    """Compare end-to-end MLA attention outputs O [M_q, 512] against BF16 reference."""
    r = ref_out.float()
    t = test_out.float()
    rel_l2 = float((r - t).norm() / r.norm().clamp_min(1e-6))
    cos = float(F.cosine_similarity(r.flatten(), t.flatten(), dim=0))
    mae = float((r - t).abs().mean())
    max_abs = float((r - t).abs().max())
    return {
        "out_rel_l2": round(rel_l2, 5),
        "out_cosine": round(cos, 6),
        "out_mae": round(mae, 5),
        "out_max_abs": round(max_abs, 5),
    }


def attention_accuracy_metrics(ref_logits: torch.Tensor, test_logits: torch.Tensor) -> Dict[str, float]:
    """Compute logit error and softmax KL(ref || test) in FP32."""
    r = ref_logits.float()
    t = test_logits.float()
    diff = (r - t).abs()
    p_ref = F.softmax(r, dim=-1)
    log_p_ref = F.log_softmax(r, dim=-1)
    log_p_test = F.log_softmax(t, dim=-1)
    kl = (p_ref * (log_p_ref - log_p_test)).sum(dim=-1)
    return {
        "logit_mae": round(float(diff.mean()), 5),
        "logit_rmse": round(float(torch.sqrt(((r - t) ** 2).mean())), 5),
        "logit_max_abs": round(float(diff.max()), 5),
        "softmax_kl_mean": round(float(kl.mean()), 6),
        "softmax_kl_max": round(float(kl.max()), 6),
        "top1_match_pct": round(float((r.argmax(-1) == t.argmax(-1)).float().mean() * 100.0), 2),
    }
