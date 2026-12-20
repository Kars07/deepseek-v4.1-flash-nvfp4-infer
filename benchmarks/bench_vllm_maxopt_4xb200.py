"""Phase 2B Benchmark: vLLM v0.31.0 Most-Optimized 4x B200 Setup on nvidia/DeepSeek-V4.1-Flash-NVFP4.

Benchmarks vLLM's flagship Blackwell SM100 serving stack:
  - Backend: FLASHMLA_SPARSE_DSV41 + kv_cache_dtype="nvfp4_ds_mla" (NVFP4 NoPE + FP8 RoPE KV cache)
    (with automatic logged fallback to FLASHINFER_MLA_SPARSE_DSV41 + fp8 if backend init rejects any arg)
  - MoE: TP=4 / EP=4, moe_backend="flashinfer_trtllm" (TRT-LLM NVFP4 MoE + MNNVL AllReduce)
  - Engine optimizations: enable_prefix_caching=True, async_scheduling=True, max_num_seqs=256,
    gpu_memory_utilization=0.90, safetensors_load_strategy="prefetch", FULL_AND_PIECEWISE CUDA graphs

Runs two suites in a single engine lifetime (minimizing 4x B200 cost):
  1. Apples-to-apples 8-step GRPO rollout (exact same 32 tasks, G=8, max_tokens=384, seeds 1000+step)
     for 1:1 comparison against Phase 2 (FLASHINFER_MLA_SPARSE_DSV41 + fp8 KV).
  2. Saturated concurrency throughput sweep (concurrency = 32, 64, 128, 256, max_tokens=256)
     with per-concurrency 4-GPU NVML telemetry (SM util, MemCtrl, HBM, Power, SM Clock).
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

# Load sibling module by explicit path (vLLM's Docker image has /vllm-workspace/benchmarks shadowing `benchmarks`)
_ROLLOUT_PATH = Path(__file__).resolve().parent / "bench_vllm_rollout_4xb200.py"
_spec = importlib.util.spec_from_file_location("_bench_vllm_rollout_4xb200", str(_ROLLOUT_PATH))
_rollout_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rollout_mod)

MODEL_DIR = _rollout_mod.MODEL_DIR
RESULTS_DIR = _rollout_mod.RESULTS_DIR
VERIFIABLE_TASKS = _rollout_mod.VERIFIABLE_TASKS
format_prompt = _rollout_mod.format_prompt
grade_completion = _rollout_mod.grade_completion
patch_vllm_engram_mxfp4_support = _rollout_mod.patch_vllm_engram_mxfp4_support

from modal_infra.telemetry import NVMLMonitor


SHARED_SYSTEM_PREFIX = (
    "You are a competition mathematics and algorithms expert. "
    "Work step by step with concise algebraic notation, verify every arithmetic step "
    "using modular checks or reverse substitution, and conclude with the exact final "
    "integer inside \\boxed{...}. Keep your reasoning crisp, structured, and self-contained.\n\n"
    "Reference rules:\n"
    "1. Always factor integers or reduce modulo prime powers when helpful.\n"
    "2. Double-check boundary conditions for recurrences, binomial coefficients, and sums.\n"
    "3. Output exactly one \\boxed{answer} at the end of your solution.\n\n"
)


def build_sweep_prompts(batch_size: int) -> List[str]:
    """Generate batch_size prompts with shared prefix + distinct problem statement (realistic RL/serving mix)."""
    prompts: List[str] = []
    n_tasks = len(VERIFIABLE_TASKS)
    for i in range(batch_size):
        q, _ = VERIFIABLE_TASKS[i % n_tasks]
        variant_tag = f"[Instance #{i + 1}] "
        prompts.append(
            f"{SHARED_SYSTEM_PREFIX}"
            f"Problem {variant_tag}{q}\n"
            f"Provide a clear step-by-step derivation and end with \\boxed{{answer}}.\n"
            f"Solution:\n"
        )
    return prompts


def run_vllm_maxopt(
    *,
    model_path: str = MODEL_DIR,
    tp_size: int = 4,
    preferred_backend: str = "FLASHMLA_SPARSE_DSV41",
    preferred_kv_dtype: str = "nvfp4_ds_mla",
    max_model_len: int = 4096,
    max_num_seqs: int = 256,
    gpu_memory_utilization: float = 0.90,
    num_grpo_steps: int = 8,
    prompts_per_step: int = 4,
    group_size: int = 8,
    grpo_max_tokens: int = 384,
    sweep_batches: List[int] | None = None,
    sweep_max_tokens: int = 256,
) -> Dict[str, Any]:
    if sweep_batches is None:
        sweep_batches = [32, 64, 128, 256]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs("/models/cache/vllm_cache", exist_ok=True)
    os.environ["VLLM_USE_RUST_FRONTEND"] = "1"
    os.environ["VLLM_ENGINE_READY_TIMEOUT_S"] = "900"
    os.environ["VLLM_CACHE_ROOT"] = "/models/cache/vllm_cache"
    os.environ["OMP_NUM_THREADS"] = "4"
    patch_vllm_engram_mxfp4_support()

    from vllm import LLM, SamplingParams
    from vllm.engine.arg_utils import EngineArgs

    valid_engine_fields = {f.name for f in dataclasses.fields(EngineArgs)}

    def make_kwargs(backend: str, kv_dtype: str) -> Dict[str, Any]:
        attn_cfg: Dict[str, Any] = {
            "backend": backend,
            "indexer_kv_dtype": "mxfp4",
            "indexer_sparse_logits": True,
        }
        if backend == "FLASHINFER_MLA_SPARSE_DSV41":
            attn_cfg["use_prefill_query_quantization"] = True

        kw: Dict[str, Any] = dict(
            model=model_path,
            tensor_parallel_size=tp_size,
            enable_expert_parallel=True,
            tokenizer_mode="auto",
            kv_cache_dtype=kv_dtype,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,
            trust_remote_code=True,
            attention_config=attn_cfg,
        )
        if "moe_backend" in valid_engine_fields:
            kw["moe_backend"] = "flashinfer_trtllm"
        if "async_scheduling" in valid_engine_fields:
            kw["async_scheduling"] = True
        if "safetensors_load_strategy" in valid_engine_fields:
            kw["safetensors_load_strategy"] = "prefetch"
        if "compilation_config" in valid_engine_fields:
            kw["compilation_config"] = {
                "cudagraph_mode": "FULL_AND_PIECEWISE",
                "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256],
            }
        return kw

    active_backend = preferred_backend
    active_kv_dtype = preferred_kv_dtype
    fallback_reason: str | None = None

    print(
        f"=== Phase 2B: 4x B200 vLLM v0.31.0 Most-Optimized Baseline ===\n"
        f"  model={model_path}\n"
        f"  preferred_backend={preferred_backend}, kv_cache_dtype={preferred_kv_dtype}\n"
        f"  tp={tp_size}, ep=True, moe_backend=flashinfer_trtllm, prefix_caching=True, async_scheduling=True\n"
        f"  max_num_seqs={max_num_seqs}, gpu_mem_util={gpu_memory_utilization}, cudagraph=FULL_AND_PIECEWISE\n"
        f"  suite1: {num_grpo_steps} GRPO steps (32/step, max_tokens={grpo_max_tokens})\n"
        f"  suite2: concurrency sweep {sweep_batches} (max_tokens={sweep_max_tokens})",
        flush=True,
    )

    t_load0 = time.perf_counter()
    with NVMLMonitor(interval_s=0.25) as load_mon:
        try:
            llm_kwargs = make_kwargs(active_backend, active_kv_dtype)
            llm = LLM(**llm_kwargs)
        except Exception as exc:
            fallback_reason = f"{type(exc).__name__}: {exc}"
            print(f"[warn] {active_backend}/{active_kv_dtype} failed: {fallback_reason}", flush=True)
            print("[warn] Falling back to FLASHINFER_MLA_SPARSE_DSV41 + kv_cache_dtype=fp8 with max-opt flags...", flush=True)
            active_backend = "FLASHINFER_MLA_SPARSE_DSV41"
            active_kv_dtype = "fp8"
            llm_kwargs = make_kwargs(active_backend, active_kv_dtype)
            llm = LLM(**llm_kwargs)
    load_s = time.perf_counter() - t_load0
    print(f"\n[load] Engine ready in {load_s:.1f}s ({active_backend} / {active_kv_dtype})", flush=True)
    print(load_mon.format_table(), flush=True)

    # Warmup (CUDA graph replay + FlashMLA/FlashInfer JIT + top-p sampling kernels)
    print("\n[warmup] Warming up decode, prefix cache & top-p sampler...", flush=True)
    warm_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=16, logprobs=1)
    _ = llm.generate([format_prompt(VERIFIABLE_TASKS[0][0])], warm_params, use_tqdm=False)
    _ = llm.generate(build_sweep_prompts(32), SamplingParams(temperature=0.7, top_p=0.95, max_tokens=16), use_tqdm=False)

    # ------------------------------------------------------------------
    # Suite 1: Exact 1:1 Apples-to-Apples 8-Step GRPO Rollout Comparison
    # ------------------------------------------------------------------
    print("\n--- Suite 1: 8-Step GRPO Rollout (1:1 vs Phase 2 FP8 Baseline) ---", flush=True)
    step_records: List[Dict[str, Any]] = []
    with NVMLMonitor(interval_s=0.15) as grpo_mon:
        for step in range(num_grpo_steps):
            start_idx = (step * prompts_per_step) % len(VERIFIABLE_TASKS)
            batch_tasks = [VERIFIABLE_TASKS[(start_idx + i) % len(VERIFIABLE_TASKS)] for i in range(prompts_per_step)]
            prompts = [format_prompt(q) for q, _ in batch_tasks]
            params = SamplingParams(
                n=group_size,
                temperature=0.8,
                top_p=0.95,
                max_tokens=grpo_max_tokens,
                logprobs=1,
                seed=1000 + step,
            )
            t0 = time.perf_counter()
            outputs = llm.generate(prompts, params, use_tqdm=False)
            dt = time.perf_counter() - t0

            step_rewards: List[float] = []
            step_exact: List[float] = []
            step_pass_at_g = 0
            step_prompt_toks = 0
            step_gen_toks = 0

            for (_, expected), req_out in zip(batch_tasks, outputs):
                p_ids = list(req_out.prompt_token_ids)
                step_prompt_toks += len(p_ids)
                group_hit = False
                for comp in req_out.outputs:
                    g_ids = list(comp.token_ids)
                    step_gen_toks += len(g_ids)
                    r = float(grade_completion(comp.text, expected))
                    is_ex = r >= 0.999
                    step_rewards.append(r)
                    step_exact.append(1.0 if is_ex else 0.0)
                    if is_ex:
                        group_hit = True
                if group_hit:
                    step_pass_at_g += 1

            n_rollouts = len(step_rewards)
            agg_gen_tps = step_gen_toks / max(dt, 1e-6)
            agg_tot_tps = (step_prompt_toks + step_gen_toks) / max(dt, 1e-6)
            rec = {
                "rollout_step": step + 1,
                "rollout_time_s": round(dt, 3),
                "reward_mean": round(statistics.mean(step_rewards), 4),
                "pass_at_1": round(statistics.mean(step_exact), 4),
                "pass_at_8": round(step_pass_at_g / len(batch_tasks), 4),
                "prompt_tokens": step_prompt_toks,
                "gen_tokens": step_gen_toks,
                "agg_gen_tok_per_s": round(agg_gen_tps, 1),
                "agg_total_tok_per_s": round(agg_tot_tps, 1),
                "per_seq_gen_tok_per_s": round(agg_gen_tps / max(n_rollouts, 1), 2),
            }
            step_records.append(rec)
            print(
                f"  [step {step + 1:02d}/{num_grpo_steps}] time={dt:5.2f}s | reward={rec['reward_mean']:.3f} | "
                f"pass@1={rec['pass_at_1']*100:5.1f}% | pass@8={rec['pass_at_8']*100:5.1f}% | "
                f"gen_tok/s={agg_gen_tps:7.1f} ({rec['per_seq_gen_tok_per_s']:5.1f}/seq)",
                flush=True,
            )

    print("\n[Suite 1 NVML Telemetry]", flush=True)
    print(grpo_mon.format_table(), flush=True)

    # ------------------------------------------------------------------
    # Suite 2: Saturated Concurrency Throughput Sweep (32, 64, 128, 256)
    # ------------------------------------------------------------------
    print("\n--- Suite 2: Saturated Concurrency Sweep (32 -> 256) ---", flush=True)
    sweep_records: List[Dict[str, Any]] = []
    for bs in sweep_batches:
        prompts = build_sweep_prompts(bs)
        # ignore_eos=True gives clean, controlled output length (256 toks/req) like `vllm bench throughput`
        params = SamplingParams(
            temperature=0.7,
            top_p=0.95,
            max_tokens=sweep_max_tokens,
            ignore_eos=True,
            seed=2000 + bs,
        )
        with NVMLMonitor(interval_s=0.10) as sw_mon:
            t0 = time.perf_counter()
            outputs = llm.generate(prompts, params, use_tqdm=False)
            dt = time.perf_counter() - t0

        prompt_toks = sum(len(o.prompt_token_ids) for o in outputs)
        gen_toks = sum(len(o.outputs[0].token_ids) for o in outputs)
        out_tps = gen_toks / max(dt, 1e-6)
        tot_tps = (prompt_toks + gen_toks) / max(dt, 1e-6)
        per_req_tps = out_tps / bs
        nv = sw_mon.summary()
        per_gpu = nv.get("per_gpu", {})
        sm_avg = round(statistics.mean([g["gpu_util_mean_pct"] for g in per_gpu.values()]), 1) if per_gpu else 0.0
        sm_max = round(max([g["gpu_util_max_pct"] for g in per_gpu.values()]), 1) if per_gpu else 0.0
        mem_avg = round(statistics.mean([g["mem_ctrl_util_mean_pct"] for g in per_gpu.values()]), 1) if per_gpu else 0.0
        pwr_avg = round(statistics.mean([g["power_mean_w"] for g in per_gpu.values()]), 1) if per_gpu else 0.0
        pwr_max = round(max([g["power_max_w"] for g in per_gpu.values()]), 1) if per_gpu else 0.0

        sw_rec = {
            "concurrency": bs,
            "elapsed_s": round(dt, 3),
            "prompt_tokens": prompt_toks,
            "gen_tokens": gen_toks,
            "output_tok_per_s": round(out_tps, 1),
            "total_tok_per_s": round(tot_tps, 1),
            "per_req_tok_per_s": round(per_req_tps, 2),
            "sm_util_avg_pct": sm_avg,
            "sm_util_max_pct": sm_max,
            "mem_ctrl_avg_pct": mem_avg,
            "power_avg_w": pwr_avg,
            "power_max_w": pwr_max,
            "nvml": nv,
        }
        sweep_records.append(sw_rec)
        print(
            f"  [batch={bs:3d}] time={dt:5.2f}s | out_tok/s={out_tps:8.1f} | tot_tok/s={tot_tps:8.1f} | "
            f"per_req={per_req_tps:5.1f} tok/s | SM={sm_avg:4.1f}% (max {sm_max:5.1f}%) | "
            f"MemCtrl={mem_avg:4.1f}% | Pwr={pwr_avg:5.1f}W (peak {pwr_max:5.1f}W)",
            flush=True,
        )

    steady_steps = step_records[3:] if len(step_records) >= 4 else step_records
    summary = {
        "config": {
            "model_path": model_path,
            "tp_size": tp_size,
            "enable_expert_parallel": True,
            "attention_backend": active_backend,
            "kv_cache_dtype": active_kv_dtype,
            "moe_backend": llm_kwargs.get("moe_backend", "auto"),
            "enable_prefix_caching": True,
            "async_scheduling": llm_kwargs.get("async_scheduling", False),
            "compilation_config": llm_kwargs.get("compilation_config"),
            "max_model_len": max_model_len,
            "max_num_seqs": max_num_seqs,
            "gpu_memory_utilization": gpu_memory_utilization,
            "fallback_reason": fallback_reason,
        },
        "load_time_s": round(load_s, 2),
        "grpo_suite": {
            "total_rollout_time_s": round(sum(r["rollout_time_s"] for r in step_records), 2),
            "median_rollout_step_s": round(statistics.median(r["rollout_time_s"] for r in step_records), 3),
            "steady_median_step_s": round(statistics.median(r["rollout_time_s"] for r in steady_steps), 3),
            "steady_mean_gen_tok_per_s": round(statistics.mean(r["agg_gen_tok_per_s"] for r in steady_steps), 1),
            "peak_gen_tok_per_s": round(max(r["agg_gen_tok_per_s"] for r in step_records), 1),
            "overall_reward_mean": round(statistics.mean(r["reward_mean"] for r in step_records), 4),
            "overall_pass_at_1": round(statistics.mean(r["pass_at_1"] for r in step_records), 4),
            "overall_pass_at_8": round(statistics.mean(r["pass_at_8"] for r in step_records), 4),
            "steps": step_records,
            "nvml": grpo_mon.summary(),
        },
        "concurrency_sweep": sweep_records,
        "load_nvml": load_mon.summary(),
    }

    out_path = os.path.join(RESULTS_DIR, "phase2b_vllm_maxopt_4xb200.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[done] Saved Phase 2B max-opt vLLM results -> {out_path}", flush=True)
    return summary


if __name__ == "__main__":
    run_vllm_maxopt()
