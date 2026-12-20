"""Phase 1 Benchmark: Shrinking Q to NVFP4 with NVFP4 KV cache on DeepSeek-V4.1-Flash MLA.

Tests exact DeepSeek-V4.1-Flash MLA dimensions:
  num_attention_heads = 64, head_dim (c_KV / q_nope) = 512, qk_rope_head_dim = 64.

Compares:
  1. bf16                : Exact BF16 Q x BF16 K
  2. nvfp4_kv_only       : BF16 Q x dequantized NVFP4 K (standard NVFP4 KV cache)
  3. nvfp4_qk_naive      : Shrunk NVFP4 Q x NVFP4 K (BF16 RoPE guard)
  4. nvfp4_qk_rht        : RHT-rotated NVFP4 Q x RHT-rotated NVFP4 K (BF16 RoPE guard)
  5. nvfp4_qk_rht_allfp4 : RHT-rotated NVFP4 Q x NVFP4 K + NVFP4 RoPE
"""
from __future__ import annotations

import json
import statistics
from typing import Any, Dict, List

import torch

from fidel_nvfp4.attention import (
    attention_accuracy_metrics,
    build_nvfp4_mla_kv_cache,
    mla_scores_bf16,
    mla_scores_nvfp4_kv_only,
    mla_scores_nvfp4_qk,
)
from modal_infra.telemetry import (
    B200_FP4_TFLOPS,
    B200_HBM_BW_GBS,
    NVMLMonitor,
    profile_top_kernels,
)


def make_realistic_mla_inputs(m_q: int, s_kv: int, head_dim: int = 512, rope_dim: int = 64):
    """Generate MLA Q_nope, Q_rope, c_KV, k_rope with realistic LLM channel outliers."""
    torch.manual_seed(2026)
    q_nope = torch.randn(m_q, head_dim, device="cuda", dtype=torch.bfloat16) * 0.5
    c_kv = torch.randn(s_kv, head_dim, device="cuda", dtype=torch.bfloat16) * 0.5
    # Inject 4% structured channel outliers (typical of transformer attention latents)
    outlier_ch = torch.randperm(head_dim, device="cuda")[: head_dim // 25]
    q_nope[:, outlier_ch] *= 8.0
    c_kv[:, outlier_ch] *= 8.0

    q_rope = torch.randn(m_q, rope_dim, device="cuda", dtype=torch.bfloat16) * 0.8
    k_rope = torch.randn(s_kv, rope_dim, device="cuda", dtype=torch.bfloat16) * 0.8
    # RoPE low-frequency pairs often carry sharper magnitudes
    q_rope[:, :8] *= 4.0
    k_rope[:, :8] *= 4.0
    return q_nope, q_rope, c_kv, k_rope


def bench_case(label: str, m_q: int, s_kv: int) -> Dict[str, Any]:
    head_dim, rope_dim = 512, 64
    q_nope, q_rope, c_kv, k_rope = make_realistic_mla_inputs(m_q, s_kv, head_dim, rope_dim)

    kv_plain = build_nvfp4_mla_kv_cache(c_kv, k_rope, use_rht=False, quantize_rope=False, rowwise=True)
    kv_rht = build_nvfp4_mla_kv_cache(c_kv, k_rope, use_rht=True, rht_seed=1337, quantize_rope=True, rowwise=True)

    flops = 2.0 * m_q * s_kv * (head_dim + rope_dim)
    bf16_kv_bytes = (c_kv.numel() + k_rope.numel()) * 2
    nvfp4_kv_hybrid_bytes = kv_plain.memory_bytes(quantize_rope=False)
    nvfp4_kv_all_bytes = kv_rht.memory_bytes(quantize_rope=True)

    def _time_ms(fn, warmup=8, iters=30):
        with torch.no_grad():
            for _ in range(warmup):
                _ = fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(iters):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                _ = fn()
                e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1))
        return statistics.median(ts)

    with torch.no_grad():
        ref = mla_scores_bf16(q_nope, q_rope, c_kv, k_rope)
        modes = {
            "bf16": lambda: mla_scores_bf16(q_nope, q_rope, c_kv, k_rope),
            "nvfp4_kv_only": lambda: mla_scores_nvfp4_kv_only(q_nope, q_rope, kv_plain),
            "nvfp4_qk_naive": lambda: mla_scores_nvfp4_qk(q_nope, q_rope, kv_plain, quantize_rope=False),
            "nvfp4_qk_rht_bf16rope": lambda: mla_scores_nvfp4_qk(q_nope, q_rope, kv_rht, quantize_rope=False),
            "nvfp4_qk_rht_allfp4": lambda: mla_scores_nvfp4_qk(q_nope, q_rope, kv_rht, quantize_rope=True),
        }
        rows = []
        t_bf16 = None
        for name, fn in modes.items():
            out = fn()
            ms = _time_ms(fn)
            if name == "bf16":
                t_bf16 = ms
            tflops = (flops / (ms * 1e-3)) / 1e12
            acc = attention_accuracy_metrics(ref, out) if name != "bf16" else {
                "logit_mae": 0.0, "logit_rmse": 0.0, "logit_max_abs": 0.0,
                "softmax_kl_mean": 0.0, "softmax_kl_max": 0.0, "top1_match_pct": 100.0,
            }
            rows.append(
                {
                    "mode": name,
                    "ms": round(ms, 4),
                    "speedup_vs_bf16": round(t_bf16 / ms, 2) if t_bf16 else 1.0,
                    "tflops": round(tflops, 1),
                    "fp4_mfu_pct": round(tflops / B200_FP4_TFLOPS * 100.0, 2),
                    **acc,
                }
            )

    return {
        "label": label,
        "M_q": m_q,
        "S_kv": s_kv,
        "kv_bytes_per_tok": {
            "bf16": round(bf16_kv_bytes / s_kv, 1),
            "nvfp4_hybrid_bf16rope": round(nvfp4_kv_hybrid_bytes / s_kv, 1),
            "nvfp4_all": round(nvfp4_kv_all_bytes / s_kv, 1),
            "compression_ratio_hybrid": round(bf16_kv_bytes / nvfp4_kv_hybrid_bytes, 2),
            "compression_ratio_all": round(bf16_kv_bytes / nvfp4_kv_all_bytes, 2),
        },
        "modes": rows,
    }


def main() -> Dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    print(f"=== Phase 1 NVFP4-Q x NVFP4-K MLA Attention Benchmark on {props.name} ===", flush=True)

    # M_q = num_query_tokens * 64 heads (DeepSeek-V4.1-Flash absorbed MLA)
    cases = [
        ("decode_bs16_ctx8k", 16 * 64, 8192),       # M_q=1024, S_kv=8192
        ("decode_bs64_ctx8k", 64 * 64, 8192),       # M_q=4096, S_kv=8192
        ("decode_bs64_ctx32k", 64 * 64, 32768),     # M_q=4096, S_kv=32768
        ("prefill_128tok_ctx16k", 128 * 64, 16384), # M_q=8192, S_kv=16384 (RL prompt scoring!)
    ]

    results = []
    with NVMLMonitor(interval_s=0.05) as mon:
        for label, m_q, s_kv in cases:
            res = bench_case(label, m_q, s_kv)
            results.append(res)
            print(f"\n--- {label} (M_q={m_q}, S_kv={s_kv}) | KV bytes/tok: {res['kv_bytes_per_tok']} ---", flush=True)
            for r in res["modes"]:
                print(
                    f"  {r['mode']:<22} | {r['ms']:7.3f} ms ({r['speedup_vs_bf16']:4.2f}x) "
                    f"| {r['tflops']:6.1f} TF/s | KL_mean={r['softmax_kl_mean']:.6f} "
                    f"| RMSE={r['logit_rmse']:.4f} | Top1={r['top1_match_pct']:5.1f}%",
                    flush=True,
                )

        # Kernel breakdown on the prefill RL prompt scoring shape
        q_n, q_r, c_k, k_r = make_realistic_mla_inputs(128 * 64, 16384)
        kv_r = build_nvfp4_mla_kv_cache(c_k, k_r, use_rht=True, rht_seed=1337, quantize_rope=False, rowwise=True)
        prof_table = profile_top_kernels(
            lambda: [mla_scores_nvfp4_qk(q_n, q_r, kv_r, quantize_rope=False) for _ in range(5)],
            top_k=12,
        )
        print("\n[Top CUDA Kernels: nvfp4_qk_rht_bf16rope (M_q=8192, S_kv=16384)]:", flush=True)
        print(prof_table, flush=True)

    print("\n[NVML Hardware Telemetry Summary]:", flush=True)
    print(mon.format_table(), flush=True)

    return {
        "device": props.name,
        "cases": results,
        "profiler_top_kernels": prof_table,
        "nvml": mon.summary(),
    }


if __name__ == "__main__":
    main()
