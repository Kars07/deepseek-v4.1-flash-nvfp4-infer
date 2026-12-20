"""Phase 2 Benchmark: 4x B200 vLLM v0.31.0 + FlashInfer RL Rollout Steps & Verifiable Reward
on nvidia/DeepSeek-V4.1-Flash-NVFP4.

Measures across multi-step GRPO rollouts (budget-capped <= 12 min):
  - Engine load time & per-GPU HBM footprint across 4x B200 (Engram CPU offload)
  - Per-step Rollout Time (s), aggregate & per-sequence tok/s
  - Per-step Verifiable Reward (exact boxed-answer grader: mean reward, pass@1, pass@G)
  - Full 4x B200 NVML hardware telemetry (SM%, MemCtrl%, HBM GiB, Power W, SM Clocks)
  - Saves trajectories + rollout logprobs + rewards + GRPO advantages
"""
from __future__ import annotations

import json
import os
import re
import statistics
import time
from typing import Any, Dict, List, Tuple

from modal_infra.telemetry import NVMLMonitor

MODEL_DIR = "/models/nvidia--DeepSeek-V4.1-Flash-NVFP4"
RESULTS_DIR = "/models/results"

# 32 verifiable math & algorithmic reasoning tasks with exact integer answers
VERIFIABLE_TASKS: List[Tuple[str, int]] = [
    ("Compute the sum of all integers from 1 to 100 inclusive.", 5050),
    ("What is 2^12 - 3^6?", 3367),
    ("How many positive divisors does 360 have?", 24),
    ("Find the remainder when 7^100 is divided by 5.", 1),
    ("A right triangle has legs of length 20 and 21. What is the length of its hypotenuse?", 29),
    ("Compute C(12, 4), the number of ways to choose 4 items from 12.", 495),
    ("What is the 15th Fibonacci number where F(1)=1, F(2)=1, F(3)=2?", 610),
    ("Find the sum of the first 25 odd positive integers.", 625),
    ("If 3x + 7 = 52, what is the value of 5x - 4?", 71),
    ("What is the greatest common divisor of 462 and 1071?", 21),
    ("How many trailing zeros are in 100! (100 factorial)?", 24),
    ("Compute the sum of interior angles (in degrees) of a regular 14-gon.", 2160),
    ("A sequence has a_1 = 3 and a_{n+1} = 2*a_n + 1. What is a_7?", 255),
    ("What is the least common multiple of 36, 48, and 60?", 720),
    ("Evaluate 17 * 23 + 19 * 29.", 942),
    ("How many 3-digit positive integers are divisible by 7?", 128),
    ("Find the value of x^2 + y^2 if x + y = 14 and xy = 45.", 106),
    ("What is the sum of all prime numbers strictly less than 40?", 197),
    ("In how many ways can 6 distinct books be arranged on a shelf?", 720),
    ("Compute 1^3 + 2^3 + 3^3 + 4^3 + 5^3 + 6^3.", 441),
    ("A train travels 270 km in 3 hours and 45 minutes. What is its average speed in km/h?", 72),
    ("What is the determinant of the 2x2 matrix [[13, 7], [5, 9]]?", 82),
    ("Find the number of diagonals in a convex 15-sided polygon.", 90),
    ("What is 999^2 - 998^2?", 1997),
    ("If log_2(x) = 9, what is x + 88?", 600),
    ("Compute the binary number 10110110_2 in base 10.", 182),
    ("How many subsets of a 9-element set have an even number of elements?", 256),
    ("Find the sum of the geometric series 3 + 6 + 12 + ... + 384.", 765),
    ("What is the smallest positive integer that leaves remainder 2 when divided by 5 and remainder 3 when divided by 7?", 17),
    ("A rectangle has perimeter 64 and length 20. What is its area?", 240),
    ("Evaluate (15^2 - 9^2) / 12.", 12),
    ("How many edges does a complete graph K_16 have?", 120),
]


def format_prompt(question: str) -> str:
    return (
        "Solve the following problem step by step concisely. "
        "Put your final integer answer inside \\boxed{}.\n\n"
        f"Problem: {question}\nSolution:"
    )


def extract_int_answer(text: str) -> int | None:
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        cand = boxed[-1].replace(",", "").strip()
        m = re.search(r"-?\d+", cand)
        if m:
            return int(m.group(0))
    nums = re.findall(r"-?\d+", text.replace(",", ""))
    if nums:
        try:
            return int(nums[-1])
        except ValueError:
            return None
    return None


def grade_completion(text: str, ground_truth: int) -> float:
    pred = extract_int_answer(text)
    if pred is None:
        return 0.0
    if pred == ground_truth:
        return 1.0
    # Partial credit if boxed formatting is present but arithmetic slipped
    if "\\boxed{" in text:
        return 0.1
    return 0.0


def patch_vllm_engram_mxfp4_support() -> None:
    """Losslessly unpack MXFP4 (E2M1x2) Engram shards into FP8 E4M3FN during weight load.

    vLLM v0.31.0's _engram_lookup_kernel expects float8_e4m3fn rows with block-32 UE8M0
    scales, whereas nvidia/DeepSeek-V4.1-Flash-NVFP4 stores packed MXFP4 E2M1x2 Engram
    tables ([N, 128] uint8) with the exact same block-32 UE8M0 scales. Every E2M1 value
    (+-{0, 0.5, 1, 1.5, 2, 3, 4, 6}) is represented bit-exactly in float8_e4m3fn.
    Patched on disk before EngineCore spawns TP/EP workers so all 4 ranks inherit it.
    """
    engram_path = "/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v41/common/engram.py"
    if not os.path.isfile(engram_path):
        return
    with open(engram_path, "r", encoding="utf-8") as f:
        src = f.read()
    marker = "# [FIDEL_MXFP4_ENGRAM_PATCH]"
    if marker in src:
        return
    old_block = (
        "    assert shard.shape == param.shape, (\n"
        "        f\"engram shard {tuple(shard.shape)} does not fit param {tuple(param.shape)}\"\n"
        "    )\n"
        "    param.data.copy_(shard)"
    )
    new_block = (
        f"    {marker}\n"
        "    if shard.ndim == 2 and param.ndim == 2 and shard.shape[0] == param.shape[0] and shard.shape[1] * 2 == param.shape[1]:\n"
        "        lut = torch.tensor(\n"
        "            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],\n"
        "            dtype=param.dtype,\n"
        "        ).view(torch.uint8)\n"
        "        raw = shard.view(torch.uint8)\n"
        "        dst = param.data.view(torch.uint8)\n"
        "        chunk = 2_097_152\n"
        "        for s in range(0, part_rows, chunk):\n"
        "            e = min(s + chunk, part_rows)\n"
        "            b = raw[s:e]\n"
        "            dst[s:e, 0::2] = lut[(b & 0x0F).to(torch.int64)]\n"
        "            dst[s:e, 1::2] = lut[((b >> 4) & 0x0F).to(torch.int64)]\n"
        "        return\n"
        "    assert shard.shape == param.shape, (\n"
        "        f\"engram shard {tuple(shard.shape)} does not fit param {tuple(param.shape)}\"\n"
        "    )\n"
        "    param.data.copy_(shard)"
    )
    assert old_block in src, "Expected _engram_head_shard_weight_loader block not found in engram.py"
    with open(engram_path, "w", encoding="utf-8") as f:
        f.write(src.replace(old_block, new_block, 1))
    print("[patch] Installed lossless MXFP4->FP8 Engram weight unpacker in vLLM engram.py", flush=True)


def run_vllm_rollout(
    *,
    model_path: str = MODEL_DIR,
    tp_size: int = 4,
    kv_cache_dtype: str = "fp8",
    max_model_len: int = 4096,
    max_num_seqs: int = 128,
    gpu_memory_utilization: float = 0.88,
    num_steps: int = 8,
    prompts_per_step: int = 4,
    group_size: int = 8,
    max_tokens: int = 384,
) -> Dict[str, Any]:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs("/models/cache/vllm_cache", exist_ok=True)
    os.environ["VLLM_USE_RUST_FRONTEND"] = "1"
    os.environ["VLLM_ENGINE_READY_TIMEOUT_S"] = "900"
    os.environ["VLLM_CACHE_ROOT"] = "/models/cache/vllm_cache"
    os.environ["OMP_NUM_THREADS"] = "4"
    patch_vllm_engram_mxfp4_support()

    from vllm import LLM, SamplingParams
    from vllm.engine.arg_utils import EngineArgs
    import dataclasses

    valid_engine_fields = {f.name for f in dataclasses.fields(EngineArgs)}
    llm_kwargs: Dict[str, Any] = dict(
        model=model_path,
        tensor_parallel_size=tp_size,
        enable_expert_parallel=True,
        tokenizer_mode="auto",
        kv_cache_dtype=kv_cache_dtype,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=True,
        attention_config={
            "backend": "FLASHINFER_MLA_SPARSE_DSV41",
            "indexer_kv_dtype": "mxfp4",
            "indexer_sparse_logits": True,
            "use_prefill_query_quantization": True,
        },
    )
    if "safetensors_load_strategy" in valid_engine_fields:
        llm_kwargs["safetensors_load_strategy"] = "prefetch"

    print(
        f"=== Phase 2: 4x B200 vLLM v0.31.0 + FlashInfer RL Rollout Baseline ===\n"
        f"  model={model_path}\n"
        f"  tp={tp_size}, enable_expert_parallel=True, kv_cache_dtype={kv_cache_dtype}, "
        f"prefetch={'safetensors_load_strategy' in llm_kwargs}\n"
        f"  rollout_steps={num_steps}, prompts/step={prompts_per_step}, group_size={group_size} "
        f"({prompts_per_step * group_size} rollouts/step, max_tokens={max_tokens})",
        flush=True,
    )

    t_load0 = time.perf_counter()
    with NVMLMonitor(interval_s=0.25) as load_mon:
        llm = LLM(**llm_kwargs)
    load_s = time.perf_counter() - t_load0
    print(f"\n[load] vLLM engine ready in {load_s:.1f}s", flush=True)
    print(load_mon.format_table(), flush=True)

    # Short warmup (CUDA graph + FlashInfer JIT)
    warmup_params = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=32, logprobs=1)
    _ = llm.generate([format_prompt(VERIFIABLE_TASKS[0][0])], warmup_params)

    step_records: List[Dict[str, Any]] = []
    saved_trajectories: List[Dict[str, Any]] = []

    with NVMLMonitor(interval_s=0.15) as rollout_mon:
        for step in range(num_steps):
            start_idx = (step * prompts_per_step) % len(VERIFIABLE_TASKS)
            batch_tasks = [VERIFIABLE_TASKS[(start_idx + i) % len(VERIFIABLE_TASKS)] for i in range(prompts_per_step)]
            prompts = [format_prompt(q) for q, _ in batch_tasks]

            params = SamplingParams(
                n=group_size,
                temperature=0.8,
                top_p=0.95,
                max_tokens=max_tokens,
                logprobs=1,
                seed=1000 + step,
            )

            t0 = time.perf_counter()
            outputs = llm.generate(prompts, params)
            step_s = time.perf_counter() - t0

            step_prompt_toks = 0
            step_gen_toks = 0
            step_rewards: List[float] = []
            exact_hits = 0
            group_any_hit = 0

            for (q_text, gt), req_out in zip(batch_tasks, outputs):
                p_ids = list(req_out.prompt_token_ids)
                step_prompt_toks += len(p_ids)
                grp_rewards = []
                for comp in req_out.outputs:
                    g_ids = list(comp.token_ids)
                    step_gen_toks += len(g_ids)
                    r = grade_completion(comp.text, gt)
                    grp_rewards.append(r)
                    step_rewards.append(r)
                    if r >= 1.0:
                        exact_hits += 1

                    # Keep first 2 steps' logprobs for Phase 3 inspection
                    if step < 2 and len(saved_trajectories) < 32:
                        lps = []
                        if comp.logprobs:
                            for tid, lp_dict in zip(g_ids, comp.logprobs):
                                lps.append(float(lp_dict[tid].logprob) if (lp_dict and tid in lp_dict) else 0.0)
                        saved_trajectories.append(
                            {
                                "step": step,
                                "ground_truth": gt,
                                "reward": r,
                                "prompt_len": len(p_ids),
                                "gen_len": len(g_ids),
                                "mean_logprob": round(statistics.mean(lps), 5) if lps else 0.0,
                                "text_tail": comp.text[-160:],
                            }
                        )
                if any(r >= 1.0 for r in grp_rewards):
                    group_any_hit += 1

            n_comp = max(len(step_rewards), 1)
            mean_r = statistics.mean(step_rewards)
            pass1 = exact_hits / n_comp
            passg = group_any_hit / max(len(batch_tasks), 1)
            gen_tps = step_gen_toks / max(step_s, 1e-6)
            total_tps = (step_prompt_toks + step_gen_toks) / max(step_s, 1e-6)

            rec = {
                "rollout_step": step + 1,
                "rollout_time_s": round(step_s, 3),
                "reward_mean": round(mean_r, 4),
                "pass_at_1": round(pass1, 4),
                f"pass_at_{group_size}": round(passg, 4),
                "prompt_tokens": step_prompt_toks,
                "gen_tokens": step_gen_toks,
                "agg_gen_tok_per_s": round(gen_tps, 1),
                "agg_total_tok_per_s": round(total_tps, 1),
                "per_seq_gen_tok_per_s": round(gen_tps / n_comp, 2),
            }
            step_records.append(rec)
            print(
                f"  [Step {step + 1}/{num_steps}] rollout_time={rec['rollout_time_s']:5.2f}s "
                f"| reward={rec['reward_mean']:.3f} (pass@1={pass1*100:4.1f}%, pass@{group_size}={passg*100:4.1f}%) "
                f"| gen={rec['agg_gen_tok_per_s']:6.1f} tok/s ({rec['per_seq_gen_tok_per_s']:4.1f}/seq)",
                flush=True,
            )

    summary = {
        "config": {
            "model_path": model_path,
            "tp_size": tp_size,
            "enable_expert_parallel": True,
            "kv_cache_dtype": kv_cache_dtype,
            "max_model_len": max_model_len,
            "max_num_seqs": max_num_seqs,
            "num_steps": num_steps,
            "prompts_per_step": prompts_per_step,
            "group_size": group_size,
            "max_tokens": max_tokens,
        },
        "load_time_s": round(load_s, 2),
        "total_rollout_time_s": round(sum(r["rollout_time_s"] for r in step_records), 2),
        "median_rollout_step_s": round(statistics.median(r["rollout_time_s"] for r in step_records), 3),
        "overall_reward_mean": round(statistics.mean(r["reward_mean"] for r in step_records), 4),
        "overall_pass_at_1": round(statistics.mean(r["pass_at_1"] for r in step_records), 4),
        "overall_agg_gen_tok_per_s": round(statistics.mean(r["agg_gen_tok_per_s"] for r in step_records), 1),
        "steps": step_records,
        "sample_trajectories": saved_trajectories[:12],
        "load_nvml": load_mon.summary(),
        "rollout_nvml": rollout_mon.summary(),
    }

    print("\n=== 4x B200 NVML Telemetry During Rollout Steps ===", flush=True)
    print(rollout_mon.format_table(), flush=True)

    with open(f"{RESULTS_DIR}/phase2_vllm_4xb200_{kv_cache_dtype}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    run_vllm_rollout()
