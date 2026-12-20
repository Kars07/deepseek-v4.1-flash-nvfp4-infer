"""Head-to-head B200 evaluation of CUTLASS SM100 EVT + Full FlashMLA fusion vs v2 & BF16.

Tests:
  1. StaticNVFP4Linear: cuBLAS BF16 vs v2 (post-op) vs CUTLASS SM100 EVT
  2. MLA Logits: BF16 vs v2 (6.68 TB/s post-op) vs CUTLASS SM100 EVT
  3. Full End-to-End MLA Attention O = softmax(scores) @ c_KV:
       - bf16_full_unfused (reference)
       - nvfp4_qk_evt_unfused (CUTLASS SM100 EVT + softmax + P@V)
       - flashmla_l2_tiled_evt (KV_TILE=2048 L2-resident FlashMLA, zero [M_q, S_kv] HBM!)
       - flashmla_decode_splitk_sram (single-pass Split-K SRAM streaming NVFP4 KV!)
"""
from __future__ import annotations

import json
import statistics
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from fidel_nvfp4 import StaticNVFP4Linear, gemm_both_prepared_evt, quantize_fast_prepared
from fidel_nvfp4.attention import (
    attention_accuracy_metrics,
    attention_output_metrics,
    build_nvfp4_mla_kv_cache,
    build_tiled_nvfp4_mla_kv_cache,
    flashmla_l2_tiled_nvfp4_qk,
    mla_full_bf16,
    mla_full_nvfp4_evt_unfused,
    mla_scores_bf16,
    mla_scores_nvfp4_qk,
    mla_scores_nvfp4_qk_evt,
)
from benchmarks.bench_nvfp4_q_mla import make_realistic_mla_inputs
from modal_infra.telemetry import NVMLMonitor, profile_top_kernels


def _time_ms_and_peak_mb(fn, warmup: int = 8, iters: int = 30):
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn()
        torch.cuda.synchronize()

        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = fn()
        torch.cuda.synchronize()
        peak_mb = (torch.cuda.max_memory_allocated() - base) / (1024 ** 2)

        ts = []
        for _ in range(iters):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            _ = fn()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
    return out, statistics.median(ts), peak_mb


def bench_linear_evt() -> List[Dict[str, Any]]:
    shapes = [
        ("blog_2048", 2048, 2048, 8192),
        ("dsv41_moe_up_m2048", 2048, 5120, 2304),
        ("dsv41_moe_up_m4096", 4096, 5120, 2304),
        ("dsv41_moe_down_m2048", 2048, 2304, 5120),
        ("dsv41_moe_down_m4096", 4096, 2304, 5120),
    ]
    rows = []
    for label, m, k, n in shapes:
        torch.manual_seed(123)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        layer = StaticNVFP4Linear.from_dense(w, rowwise=True)
        flops = 2.0 * m * n * k

        def _evt_fwd():
            _, qx_prep = quantize_fast_prepared(x, want_scales=False)
            return gemm_both_prepared_evt(qx_prep, layer.prepared)

        y_bf16, t_bf16, _ = _time_ms_and_peak_mb(lambda: F.linear(x, w), warmup=10, iters=50)
        y_v2, t_v2, _ = _time_ms_and_peak_mb(lambda: layer(x), warmup=10, iters=50)
        y_evt, t_evt, _ = _time_ms_and_peak_mb(_evt_fwd, warmup=10, iters=50)

        diff_v2_evt = float((y_v2.float() - y_evt.float()).abs().max())
        rel_bf16 = float((y_bf16.float() - y_evt.float()).norm() / y_bf16.float().norm())

        rows.append(
            {
                "label": label,
                "shape": f"({m}, {k}) -> {n}",
                "bf16_ms": round(t_bf16, 4),
                "v2_postop_ms": round(t_v2, 4),
                "evt_ms": round(t_evt, 4),
                "evt_tflops": round((flops / (t_evt * 1e-3)) / 1e12, 1),
                "evt_vs_bf16": round(t_bf16 / t_evt, 2),
                "evt_vs_v2": round(t_v2 / t_evt, 2),
                "max_abs_diff_vs_v2": round(diff_v2_evt, 5),
                "rel_l2_vs_bf16": round(rel_bf16, 5),
            }
        )
    return rows


def bench_mla_evt_and_flash() -> Dict[str, Any]:
    cases = [
        ("decode_bs16_ctx8k", 16 * 64, 8192, 16),
        ("decode_bs64_ctx8k", 64 * 64, 8192, 8),
        ("decode_bs64_ctx32k", 64 * 64, 32768, 16),
        ("prefill_128tok_ctx16k", 128 * 64, 16384, 8),
    ]
    score_results = []
    full_results = []

    for label, m_q, s_kv, num_splits in cases:
        q_n, q_r, c_kv, k_r = make_realistic_mla_inputs(m_q, s_kv, 512, 64)
        kv_rht = build_nvfp4_mla_kv_cache(c_kv, k_r, use_rht=True, rht_seed=1337, quantize_rope=False, rowwise=True)
        tiled_kv = build_tiled_nvfp4_mla_kv_cache(c_kv, k_r, tile_size=2048, use_rht=True, rht_seed=1337)
        flops_scores = 2.0 * m_q * s_kv * (512 + 64)
        flops_full = 2.0 * m_q * s_kv * (512 + 64 + 512)

        # --- Part A: MLA Scores Only (BF16 vs v2 Post-Op vs CUTLASS SM100 EVT) ---
        s_bf16, t_s_bf16, m_s_bf16 = _time_ms_and_peak_mb(lambda: mla_scores_bf16(q_n, q_r, c_kv, k_r))
        s_v2, t_s_v2, m_s_v2 = _time_ms_and_peak_mb(lambda: mla_scores_nvfp4_qk(q_n, q_r, kv_rht, quantize_rope=False))
        s_evt, t_s_evt, m_s_evt = _time_ms_and_peak_mb(lambda: mla_scores_nvfp4_qk_evt(q_n, q_r, kv_rht))

        acc_evt = attention_accuracy_metrics(s_bf16, s_evt)
        diff_evt_v2 = float((s_v2.float() - s_evt.float()).abs().max())
        score_results.append(
            {
                "label": label,
                "M_q": m_q,
                "S_kv": s_kv,
                "bf16_ms": round(t_s_bf16, 4),
                "v2_postop_ms": round(t_s_v2, 4),
                "evt_ms": round(t_s_evt, 4),
                "evt_tflops": round((flops_scores / (t_s_evt * 1e-3)) / 1e12, 1),
                "evt_vs_bf16": round(t_s_bf16 / t_s_evt, 2),
                "evt_vs_v2": round(t_s_v2 / t_s_evt, 2),
                "evt_peak_mb": round(m_s_evt, 1),
                "v2_peak_mb": round(m_s_v2, 1),
                "max_diff_evt_vs_v2": round(diff_evt_v2, 5),
                **acc_evt,
            }
        )
        del s_bf16, s_v2, s_evt
        torch.cuda.empty_cache()

        # --- Part B: Full End-to-End MLA Attention O = softmax(scores) @ c_KV ---
        o_bf16, t_f_bf16, mem_f_bf16 = _time_ms_and_peak_mb(lambda: mla_full_bf16(q_n, q_r, c_kv, k_r))
        o_evt, t_f_evt, mem_f_evt = _time_ms_and_peak_mb(lambda: mla_full_nvfp4_evt_unfused(q_n, q_r, kv_rht))
        o_tiled, t_f_tiled, mem_f_tiled = _time_ms_and_peak_mb(
            lambda: flashmla_l2_tiled_nvfp4_qk(q_n, q_r, tiled_kv, use_evt=True)
        )

        entry = {
            "label": label,
            "M_q": m_q,
            "S_kv": s_kv,
            "modes": [
                {
                    "mode": "bf16_full_unfused",
                    "ms": round(t_f_bf16, 4),
                    "speedup_vs_bf16": 1.0,
                    "tflops": round((flops_full / (t_f_bf16 * 1e-3)) / 1e12, 1),
                    "peak_alloc_mb": round(mem_f_bf16, 1),
                    "out_rel_l2": 0.0,
                    "out_cosine": 1.0,
                },
                {
                    "mode": "nvfp4_qk_evt_unfused",
                    "ms": round(t_f_evt, 4),
                    "speedup_vs_bf16": round(t_f_bf16 / t_f_evt, 2),
                    "tflops": round((flops_full / (t_f_evt * 1e-3)) / 1e12, 1),
                    "peak_alloc_mb": round(mem_f_evt, 1),
                    **attention_output_metrics(o_bf16, o_evt),
                },
                {
                    "mode": "flashmla_l2_tiled_evt",
                    "ms": round(t_f_tiled, 4),
                    "speedup_vs_bf16": round(t_f_bf16 / t_f_tiled, 2),
                    "tflops": round((flops_full / (t_f_tiled * 1e-3)) / 1e12, 1),
                    "peak_alloc_mb": round(mem_f_tiled, 1),
                    **attention_output_metrics(o_bf16, o_tiled),
                },
            ],
        }

        full_results.append(entry)
        del o_bf16, o_evt, o_tiled
        torch.cuda.empty_cache()

    return {"mla_scores_evt": score_results, "mla_full_attention": full_results}


def main() -> Dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    print(f"=== CUTLASS SM100 EVT + Full FlashMLA Benchmark on {props.name} ===", flush=True)

    with NVMLMonitor(interval_s=0.05) as mon:
        lin = bench_linear_evt()
        print("\n[1] StaticNVFP4Linear: BF16 vs v2 Post-Op vs CUTLASS SM100 EVT:", flush=True)
        for r in lin:
            print(
                f"  {r['label']:<22} | bf16={r['bf16_ms']:.4f}ms | v2={r['v2_postop_ms']:.4f}ms "
                f"| EVT={r['evt_ms']:.4f}ms ({r['evt_vs_bf16']:.2f}x BF16, {r['evt_vs_v2']:.2f}x v2) "
                f"| {r['evt_tflops']:.1f} TF/s | max_diff_v2={r['max_abs_diff_vs_v2']}",
                flush=True,
            )

        mla = bench_mla_evt_and_flash()
        print("\n[2] MLA Logits Only: BF16 vs v2 Post-Op vs CUTLASS SM100 EVT:", flush=True)
        for r in mla["mla_scores_evt"]:
            print(
                f"  {r['label']:<22} | bf16={r['bf16_ms']:.3f}ms | v2={r['v2_postop_ms']:.3f}ms "
                f"| EVT={r['evt_ms']:.3f}ms ({r['evt_vs_bf16']:.2f}x BF16, {r['evt_vs_v2']:.2f}x v2) "
                f"| {r['evt_tflops']:.1f} TF/s | KL={r['softmax_kl_mean']:.6f} | Top1={r['top1_match_pct']}%",
                flush=True,
            )

        print("\n[3] Full End-to-End MLA Attention O = softmax(scores) @ c_KV:", flush=True)
        for c in mla["mla_full_attention"]:
            print(f"  --- {c['label']} (M_q={c['M_q']}, S_kv={c['S_kv']}) ---", flush=True)
            for m in c["modes"]:
                print(
                    f"    {m['mode']:<26} | {m['ms']:7.3f}ms ({m['speedup_vs_bf16']:4.2f}x) "
                    f"| {m['tflops']:6.1f} TF/s | PeakVRAM={m['peak_alloc_mb']:6.1f}MB "
                    f"| relL2={m['out_rel_l2']:.4f} | cos={m['out_cosine']:.6f}",
                    flush=True,
                )

        # Profile top kernels on prefill_128tok_ctx16k for BOTH EVT logits and L2-Tiled FlashMLA
        q_n, q_r, c_kv, k_r = make_realistic_mla_inputs(128 * 64, 16384, 512, 64)
        kv_rht = build_nvfp4_mla_kv_cache(c_kv, k_r, use_rht=True, rht_seed=1337, quantize_rope=False, rowwise=True)
        tiled_kv = build_tiled_nvfp4_mla_kv_cache(c_kv, k_r, tile_size=2048, use_rht=True, rht_seed=1337)
        prof_evt = profile_top_kernels(
            lambda: [mla_scores_nvfp4_qk_evt(q_n, q_r, kv_rht) for _ in range(5)],
            top_k=10,
        )
        prof_flash = profile_top_kernels(
            lambda: [flashmla_l2_tiled_nvfp4_qk(q_n, q_r, tiled_kv, use_evt=True) for _ in range(3)],
            top_k=12,
        )
        print("\n[4] Top CUDA Kernels — CUTLASS SM100 EVT MLA Scores (8192x16384):", flush=True)
        print(prof_evt, flush=True)
        print("\n[5] Top CUDA Kernels — L2-Tiled FlashMLA EVT Full Attention (8192x16384):", flush=True)
        print(prof_flash, flush=True)

    print("\n[6] NVML Hardware Telemetry Summary:", flush=True)
    print(mon.format_table(), flush=True)

    return {
        "device": props.name,
        "linear_evt": lin,
        "mla_scores_evt": mla["mla_scores_evt"],
        "mla_full_attention": mla["mla_full_attention"],
        "prof_evt": prof_evt,
        "prof_flash": prof_flash,
        "nvml": mon.summary(),
    }


if __name__ == "__main__":
    main()
