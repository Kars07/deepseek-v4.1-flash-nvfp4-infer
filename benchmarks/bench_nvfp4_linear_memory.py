"""Phase 1 Benchmark: NVFP4 linear memory table, DeepSeek-V4.1-Flash MoE shapes,
static inference fast path, and GPU utilization telemetry on B200 (SM100).
"""
from __future__ import annotations

import json
import statistics
import time
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

import fidel_nvfp4
from fidel_nvfp4 import (
    StaticNVFP4Linear,
    gemm,
    nvfp4_linear,
    quantize,
    set_causal_runtime,
)
from modal_infra.telemetry import (
    B200_BF16_TFLOPS,
    B200_FP4_TFLOPS,
    B200_HBM_BW_GBS,
    NVMLMonitor,
    format_memory_table,
    measure_linear_memory_and_perf,
    profile_top_kernels,
)


def run_memory_table_for_shape(
    m: int,
    k: int,
    n: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    rowwise: bool = True,
) -> Dict[str, Any]:
    """Measure default / high precision / dequantized / bf16 memory & perf for (M, K) -> N."""
    torch.manual_seed(42)
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    grad_out = torch.randn(m, n, device="cuda", dtype=dtype)
    weight = torch.randn(n, k, device="cuda", dtype=dtype, requires_grad=True)

    def _zero():
        weight.grad = None

    rows = []
    # 1) default: NVFP4 forward + NVFP4 RHT+EDEN backward
    rows.append(
        measure_linear_memory_and_perf(
            "default",
            lambda inp: nvfp4_linear(inp, weight, mode="default", seed=7, rowwise=rowwise),
            x,
            grad_out,
            zero_grad_fn=_zero,
        )
    )
    # 2) high precision: Per-token NVFP4 forward + BF16 high-precision backward
    rows.append(
        measure_linear_memory_and_perf(
            "high precision",
            lambda inp: nvfp4_linear(inp, weight, mode="high_precision", seed=7, rowwise=rowwise),
            x,
            grad_out,
            zero_grad_fn=_zero,
        )
    )
    # 3) dequantized: Per-token NVFP4 forward + dequantized-NVFP4 BF16 backward
    rows.append(
        measure_linear_memory_and_perf(
            "dequantized",
            lambda inp: nvfp4_linear(inp, weight, mode="dequantized", seed=7, rowwise=rowwise),
            x,
            grad_out,
            zero_grad_fn=_zero,
        )
    )
    # 4) bf16 reference: PyTorch cuBLAS BF16 F.linear
    rows.append(
        measure_linear_memory_and_perf(
            "bf16_cublas",
            lambda inp: F.linear(inp, weight),
            x,
            grad_out,
            zero_grad_fn=_zero,
        )
    )

    table_str = format_memory_table(rows, baseline_mode="default")
    return {
        "shape": {"M": m, "K": k, "N": n, "dtype": str(dtype), "rowwise": rowwise},
        "table": table_str,
        "rows": [r.__dict__ for r in rows],
    }


def run_inference_fastpath_benchmark(shapes: List[tuple]) -> Dict[str, Any]:
    """Compare StaticNVFP4Linear (pre-packed + BF16 epilogue) vs re-quantizing fwd vs cuBLAS BF16."""
    results = []
    for label, m, k, n in shapes:
        torch.manual_seed(123)
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        static_layer = StaticNVFP4Linear.from_dense(w, rowwise=True)

        flops = 2.0 * m * n * k
        # Approximate HBM bytes moved: BF16 read x + NVFP4 read w (0.5625 B/elem) + BF16 write y
        bytes_nvfp4 = m * k * 2 + n * k * 0.5625 + m * n * 2
        bytes_bf16 = m * k * 2 + n * k * 2 + m * n * 2

        def _bench(fn, warmup=10, iters=50):
            with torch.no_grad():
                for _ in range(warmup):
                    _ = fn()
                torch.cuda.synchronize()
                times = []
                for _ in range(iters):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    _ = fn()
                    e1.record()
                    torch.cuda.synchronize()
                    times.append(e0.elapsed_time(e1))
            return statistics.median(times)

        t_bf16 = _bench(lambda: F.linear(x, w))
        t_static = _bench(lambda: static_layer(x))
        # Unoptimized baseline: quantizing both X and W every forward with FP32 epilogue
        t_repack_fp32 = _bench(
            lambda: gemm(quantize(x, rowwise=True), quantize(w, rowwise=False), out_dtype=torch.float32).to(torch.bfloat16)
        )

        # Forward accuracy parity check
        with torch.no_grad():
            y_ref = F.linear(x, w).float()
            y_nvfp4 = static_layer(x).float()
            rel_err = float((y_ref - y_nvfp4).norm() / y_ref.norm().clamp_min(1e-6))

        results.append(
            {
                "label": label,
                "shape": f"({m}, {k}) -> {n}",
                "bf16_ms": round(t_bf16, 4),
                "bf16_tflops": round((flops / (t_bf16 * 1e-3)) / 1e12, 1),
                "bf16_bw_gbs": round((bytes_bf16 / (t_bf16 * 1e-3)) / 1e9, 1),
                "repack_fp32_ms": round(t_repack_fp32, 4),
                "static_nvfp4_ms": round(t_static, 4),
                "static_nvfp4_tflops": round((flops / (t_static * 1e-3)) / 1e12, 1),
                "static_nvfp4_fp4_mfu_pct": round(((flops / (t_static * 1e-3)) / 1e12) / B200_FP4_TFLOPS * 100.0, 2),
                "static_nvfp4_bw_gbs": round((bytes_nvfp4 / (t_static * 1e-3)) / 1e9, 1),
                "static_nvfp4_bw_pct": round(((bytes_nvfp4 / (t_static * 1e-3)) / 1e9) / B200_HBM_BW_GBS * 100.0, 2),
                "speedup_vs_repack": round(t_repack_fp32 / t_static, 2),
                "speedup_vs_bf16": round(t_bf16 / t_static, 2),
                "rel_l2_error": round(rel_err, 5),
            }
        )
    return {"inference_fastpath": results}


def run_gradient_spike_diagnostic(m: int = 2048, k: int = 5120, n: int = 2304) -> Dict[str, Any]:
    """Compare dX / dW gradient accuracy & spike behavior under outlier-heavy activations."""
    torch.manual_seed(99)
    # Construct heavy-tailed MoE-like activations (5% outlier channels with 12x scale)
    x_base = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
    outlier_cols = torch.randperm(k, device="cuda")[: k // 20]
    x_base[:, outlier_cols] *= 12.0
    w_base = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * (1.0 / (k ** 0.5))
    g_out = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)

    # Exact BF16 reference gradients
    x_ref = x_base.detach().clone().requires_grad_(True)
    w_ref = w_base.detach().clone().requires_grad_(True)
    y_ref = F.linear(x_ref, w_ref)
    y_ref.backward(g_out)

    # Exact quantized-forward true gradient reference (dequantized in FP32)
    qx_ref = quantize(x_base, rowwise=True)
    qw_ref = quantize(w_base, rowwise=False)
    dx_qtrue = g_out.float() @ qw_ref.dequantize(dtype=torch.float32)
    dw_qtrue = g_out.float().T @ qx_ref.dequantize(dtype=torch.float32)

    out: Dict[str, Any] = {}
    for mode in ("default", "high_precision", "dequantized"):
        xm = x_base.detach().clone().requires_grad_(True)
        wm = w_base.detach().clone().requires_grad_(True)
        ym = nvfp4_linear(xm, wm, mode=mode, seed=11, rowwise=True)
        ym.backward(g_out)
        dx = xm.grad.float()
        dw = wm.grad.float()
        out[mode] = {
            "fwd_rel_l2_vs_bf16": round(float((ym.float() - y_ref.float()).norm() / y_ref.float().norm()), 5),
            "dx_cos_vs_bf16": round(float(F.cosine_similarity(dx.flatten(), x_ref.grad.float().flatten(), dim=0)), 6),
            "dw_cos_vs_bf16": round(float(F.cosine_similarity(dw.flatten(), w_ref.grad.float().flatten(), dim=0)), 6),
            "dx_cos_vs_qtrue": round(float(F.cosine_similarity(dx.flatten(), dx_qtrue.flatten(), dim=0)), 6),
            "dw_cos_vs_qtrue": round(float(F.cosine_similarity(dw.flatten(), dw_qtrue.flatten(), dim=0)), 6),
            "dx_norm": round(float(dx.norm()), 4),
            "dw_norm": round(float(dw.norm()), 4),
            "dw_norm_ratio_vs_bf16": round(float(dw.norm() / w_ref.grad.float().norm()), 4),
        }
    return out


def main() -> Dict[str, Any]:
    set_causal_runtime(True)
    props = torch.cuda.get_device_properties(0)
    print(f"=== Phase 1 NVFP4 Linear Benchmark on {props.name} (SM{props.major}{props.minor}) ===", flush=True)

    with NVMLMonitor(interval_s=0.05) as mon:
        # 1) Exact blog table shape: (2048, 2048) -> 8192
        blog_shape = run_memory_table_for_shape(2048, 2048, 8192, dtype=torch.bfloat16, rowwise=True)
        print("\n[1] Blog Reference Shape: (2048, 2048) -> 8192 (dtype=bfloat16, per-token NVFP4)", flush=True)
        print(blog_shape["table"], flush=True)

        # 2) Exact DeepSeek-V4.1-Flash MoE expert shapes
        dsv41_up = run_memory_table_for_shape(2048, 5120, 2304, dtype=torch.bfloat16, rowwise=True)
        print("\n[2] DeepSeek-V4.1-Flash MoE Up/Gate Shape: (2048, 5120) -> 2304", flush=True)
        print(dsv41_up["table"], flush=True)

        dsv41_down = run_memory_table_for_shape(2048, 2304, 5120, dtype=torch.bfloat16, rowwise=True)
        print("\n[3] DeepSeek-V4.1-Flash MoE Down Shape: (2048, 2304) -> 5120", flush=True)
        print(dsv41_down["table"], flush=True)

        # 3) Static inference / RL rollout fast path across decode & prefill batch sizes
        inf_shapes = [
            ("blog_2048", 2048, 2048, 8192),
            ("dsv41_moe_up_m128", 128, 5120, 2304),
            ("dsv41_moe_up_m512", 512, 5120, 2304),
            ("dsv41_moe_up_m2048", 2048, 5120, 2304),
            ("dsv41_moe_up_m4096", 4096, 5120, 2304),
            ("dsv41_moe_down_m2048", 2048, 2304, 5120),
            ("dsv41_moe_down_m4096", 4096, 2304, 5120),
        ]
        inf_res = run_inference_fastpath_benchmark(inf_shapes)
        print("\n[4] Static Pre-Packed NVFP4 Inference Fast Path vs Repack-FP32 vs cuBLAS BF16:", flush=True)
        print(json.dumps(inf_res["inference_fastpath"], indent=2), flush=True)

        # 4) Gradient parity & outlier spike diagnostic
        grad_diag = run_gradient_spike_diagnostic(2048, 5120, 2304)
        print("\n[5] Heavy-Tailed Outlier Gradient Diagnostic (2048, 5120) -> 2304:", flush=True)
        print(json.dumps(grad_diag, indent=2), flush=True)

        # 5) Top CUDA kernels breakdown on dequantized vs high_precision backward
        x_p = torch.randn(2048, 5120, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w_p = torch.randn(2304, 5120, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        g_p = torch.randn(2048, 2304, device="cuda", dtype=torch.bfloat16)

        def _step_deq():
            for _ in range(5):
                x_p.grad = None
                w_p.grad = None
                y = nvfp4_linear(x_p, w_p, mode="dequantized", seed=7, rowwise=True)
                y.backward(g_p)

        prof_table = profile_top_kernels(_step_deq, top_k=12)
        print("\n[6] Top CUDA Kernels (5 iters of dequantized mode, 2048x5120->2304):", flush=True)
        print(prof_table, flush=True)

    print("\n[7] NVML Hardware Telemetry Summary:", flush=True)
    print(mon.format_table(), flush=True)

    return {
        "device": props.name,
        "blog_shape": blog_shape,
        "dsv41_up": dsv41_up,
        "dsv41_down": dsv41_down,
        "inference_fastpath": inf_res["inference_fastpath"],
        "gradient_diagnostic": grad_diag,
        "profiler_top_kernels": prof_table,
        "nvml": mon.summary(),
    }


if __name__ == "__main__":
    main()
